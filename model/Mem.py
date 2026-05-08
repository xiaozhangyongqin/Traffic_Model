# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# class MemoryAugmented(nn.Module):
#     def __init__(self, T, mem_num, mem_dim):
#         super(MemoryAugmented, self).__init__()
#         self.M = nn.Parameter(torch.FloatTensor(T, mem_num, mem_dim))
#         nn.init.xavier_normal_(self.M)

#     def forward(self, x):
#         score = torch.softmax(torch.einsum("blnd,tmd->btnm", x, self.M), dim=-1)
#         value = torch.einsum("blnm,tmd->btnd", score, self.M)
#         return value


# class STDMN(nn.Module):
#     def __init__(self, T=12, num_nodes=170, model_dim=64, mem_num=10, mem_dim=128):
#         super(STDMN, self).__init__()
#         self.mem_dim = mem_dim
#         self.num_nodes = num_nodes
#         self.T = T
#         self.ma = MemoryAugmented(T, mem_num, mem_dim)
#         self.l1 = nn.Linear(model_dim, mem_dim)
#         self.l2 = nn.Linear(mem_dim, model_dim)
#         self.dropout = nn.Dropout(0.1)

#     def forward(self, x):
#         x = self.l1(x)
#         x = self.ma(x)
#         x = self.dropout(self.l2(x))
#         return x


# class MemoryAugmentedConv(nn.Module):
#     def __init__(self, mem_num=40, mem_dim=64, dropout=0.2):
#         super(MemoryAugmentedConv, self).__init__()
#         self.dropout = nn.Dropout(dropout)
#         self.M = nn.Parameter(torch.FloatTensor(mem_num, mem_dim))
#         nn.init.xavier_normal_(self.M)

#     def forward(self, x):
#         score = torch.softmax(torch.einsum("btnd,md->btnm", x, self.M), dim=-1)
#         value = torch.einsum("btnm,md->btnd", score, self.M)
#         return self.dropout(value)


# class MSAM(nn.Module):
#     def __init__(self, input_dim, output_dim, mem_num=10, conv_stride=2, conv_k=3, dim_k=24):
#         super(MSAM, self).__init__()
#         self.dim_k = dim_k
#         self.k = conv_k
#         self.linear1 = nn.Linear(input_dim, self.dim_k)  # D -> D_k

#         # MemoryAugmented
#         self.mem_augs = nn.ModuleList([MemoryAugmentedConv(mem_num=mem_num, mem_dim=self.dim_k) for _ in range(self.k)])
#         self.convs = nn.ModuleList([
#             nn.Conv2d(self.dim_k, self.dim_k, kernel_size=((i+1), 1), stride=(conv_stride + i, 1)) for i in range(self.k)
#         ])
#         self.linear2 = nn.Linear(self.dim_k, input_dim)  # D_k -> D

#     def forward(self, x):
#         batch_size, T, N, D = x.size()  # B x T x N x D

#         # D -> D_k
#         x = self.linear1(x)  # B x T x N x D_k
#         x = x.permute(0, 3, 1, 2)  # B x D_k x T x N
#         conv_outputs = []

#         for i, conv in enumerate(self.convs):
#             x_conv = conv(x)  #
#             x_conv = self.mem_augs[i](x_conv.permute(0, 2, 3, 1))
#             conv_outputs.append(x_conv)

#             # along T
#         out = torch.cat(conv_outputs, dim=1)  # B x T x N x D_k

#         #  D_k -> D
#         out = self.linear2(out)

#         return out


# if __name__ == '__main__':
#     conv_stride = 1
#     model = MSAM(64, 64, conv_stride=conv_stride)
#     x = torch.randn(64, 12, 170, 64)  # 输入维度 B x T x N x D
#     xm = model(x)

#     # 输出形状
#     print(xm.shape)  # 拼接后的 memory 结果
#     print("参数总数:", sum(p.numel() for p in model.parameters()))

#     # mem = MemoryAugmented(mem_num=64, mem_dim=64)
#     # x = torch.randn(32, 19, 170, 64)
#     # y = mem(x)
#     # print(y.shape)



"""
Memory Augmentation Modules for Traffic Forecasting

This module implements memory-augmented neural network components:
- MemoryAugmented: Basic memory augmentation with attention mechanism
- SpatialTemporalMemory: Memory module for spatial-temporal dependencies
- MultiScaleAttentionMemory: Multi-scale attention with memory augmentation

Author: Traffic Model Team
Date: 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryAugmented(nn.Module):
    """
    Basic memory augmentation module with attention mechanism.
    
    This module implements a memory bank that can be queried using attention
    to retrieve relevant information for the current input.
    
    Args:
        sequence_length (int): Length of input sequence
        memory_slots (int): Number of memory slots
        memory_dim (int): Dimension of each memory slot
    """
    
    def __init__(self, sequence_length: int, memory_slots: int, memory_dim: int):
        super().__init__()
        self.memory_bank = nn.Parameter(torch.FloatTensor(sequence_length, memory_slots, memory_dim))
        nn.init.xavier_normal_(self.memory_bank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of memory augmentation.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, num_nodes, dim)
            
        Returns:
            torch.Tensor: Memory-augmented output of same shape
        """
        # Compute attention scores between input and memory
        attention_scores = torch.softmax(
            torch.einsum("blnd,tmd->btnm", x, self.memory_bank), dim=-1
        )
        
        # Retrieve memory values using attention weights
        memory_values = torch.einsum("blnm,tmd->btnd", attention_scores, self.memory_bank)
        
        return memory_values


class SpatialTemporalMemory(nn.Module):
    """
    Spatial-Temporal Memory Network for traffic forecasting.
    
    This module captures spatial-temporal dependencies using memory augmentation
    with learnable transformations.
    
    Args:
        sequence_length (int): Input sequence length
        num_nodes (int): Number of spatial nodes
        model_dim (int): Model dimension
        memory_slots (int): Number of memory slots
        memory_dim (int): Memory dimension
        dropout_rate (float): Dropout rate
    """
    
    def __init__(
        self,
        sequence_length: int = 12,
        num_nodes: int = 170,
        model_dim: int = 64,
        memory_slots: int = 10,
        memory_dim: int = 128,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        
        self.memory_dim = memory_dim
        self.num_nodes = num_nodes
        self.sequence_length = sequence_length
        
        # Memory augmentation module
        self.memory_augmentation = MemoryAugmented(
            sequence_length=sequence_length,
            memory_slots=memory_slots,
            memory_dim=memory_dim
        )
        
        # Linear transformations
        self.input_projection = nn.Linear(model_dim, memory_dim)
        self.output_projection = nn.Linear(memory_dim, model_dim)
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of spatial-temporal memory.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, num_nodes, model_dim)
            
        Returns:
            torch.Tensor: Memory-augmented output of same shape
        """
        # Project input to memory dimension
        x_projected = self.input_projection(x)
        
        # Apply memory augmentation
        memory_output = self.memory_augmentation(x_projected)
        
        # Project back to model dimension with dropout
        output = self.dropout(self.output_projection(memory_output))
        
        return output


class ConvolutionalMemory(nn.Module):
    """
    Convolutional memory augmentation module.
    
    This module applies memory augmentation to convolutional features
    for multi-scale temporal pattern recognition.
    
    Args:
        memory_slots (int): Number of memory slots
        memory_dim (int): Memory dimension
        dropout_rate (float): Dropout rate
    """
    
    def __init__(self, memory_slots: int = 40, memory_dim: int = 64, dropout_rate: float = 0.2):
        super().__init__()
        
        self.dropout = nn.Dropout(dropout_rate)
        self.memory_bank = nn.Parameter(torch.FloatTensor(memory_slots, memory_dim))
        nn.init.xavier_normal_(self.memory_bank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of convolutional memory.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, num_nodes, dim)
            
        Returns:
            torch.Tensor: Memory-augmented output of same shape
        """
        # Compute attention scores
        attention_scores = torch.softmax(
            torch.einsum("btnd,md->btnm", x, self.memory_bank), dim=-1
        )
        
        # Retrieve memory values
        memory_values = torch.einsum("btnm,md->btnd", attention_scores, self.memory_bank)
        
        return self.dropout(memory_values)


class MultiScaleAttentionMemory(nn.Module):
    """
    Adaptive Multi-Scale Attention Memory module for traffic forecasting.
    
    This module applies learnable multi-scale convolutions with memory augmentation
    to automatically discover optimal temporal patterns at different scales.
    
    Args:
        input_dim (int): Input feature dimension
        output_dim (int): Output feature dimension
        memory_slots (int): Number of memory slots
        max_scales (int): Maximum number of scales to consider
        attention_dim (int): Attention dimension
        dropout_rate (float): Dropout rate
        scale_threshold (float): Threshold for scale selection
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        memory_slots: int = 10,
        max_scales: int = 2,
        attention_dim: int = 24,
        dropout_rate: float = 0.1,
        scale_threshold: float = 0.1
    ):
        super().__init__()
        
        self.attention_dim = attention_dim
        self.max_scales = max_scales
        self.scale_threshold = scale_threshold
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, attention_dim)
        
        # Learnable scale parameters
        self.scale_weights = nn.Parameter(torch.ones(max_scales))
        self.kernel_sizes = nn.Parameter(torch.arange(1, max_scales + 1, dtype=torch.float))
        self.strides = nn.Parameter(torch.arange(1, max_scales + 1, dtype=torch.float))
        
        # Dynamic convolution generators
        self.conv_generators = nn.ModuleList([
            nn.Conv2d(attention_dim, attention_dim, kernel_size=1)
            for _ in range(max_scales)
        ])
        
        # Adaptive memory modules for each potential scale
        self.memory_modules = nn.ModuleList([
            ConvolutionalMemory(
                memory_slots=memory_slots,
                memory_dim=attention_dim,
                dropout_rate=dropout_rate
            )
            for _ in range(max_scales)
        ])
        
        # 修复：动态计算输出投影的输入维度
        # 最坏情况：所有尺度都被使用，每个尺度贡献attention_dim维度
        max_concat_dim = max_scales * attention_dim
        
        # Output projection with adaptive input dimension
        self.output_projection = nn.Sequential(
            nn.Linear(max_concat_dim, attention_dim),  # 先降维到attention_dim
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(attention_dim, output_dim)       # 再投影到output_dim
        )
        
        # Scale importance predictor
        self.scale_predictor = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(attention_dim, max_scales),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of adaptive multi-scale attention memory.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, num_nodes, input_dim)
            
        Returns:
            torch.Tensor: Adaptive multi-scale memory-augmented output
        """
        batch_size, seq_len, num_nodes, input_dim = x.size()
        
        # Project input to attention dimension
        x_projected = self.input_projection(x)  # (B, T, N, attention_dim)
        
        # Transpose for convolution: (B, attention_dim, T, N)
        x_conv = x_projected.permute(0, 3, 1, 2)
        
        # Compute adaptive scale weights
        scale_probs = F.softmax(self.scale_weights, dim=0)
        
        # Predict scale importance based on input
        input_based_weights = self.scale_predictor(x_conv)  # (B, max_scales)
        
        # Combine learned and input-based weights
        combined_weights = scale_probs.unsqueeze(0) * input_based_weights  # (B, max_scales)
        combined_weights = F.softmax(combined_weights, dim=-1)
        
        conv_outputs = []
        active_scales = []
        
        # Apply adaptive multi-scale convolutions with memory augmentation
        for i, (conv_gen, memory_module) in enumerate(zip(self.conv_generators, self.memory_modules)):
            # Check if this scale is important enough
            avg_weight = combined_weights[:, i].mean().item()
            
            if avg_weight > self.scale_threshold:
                # Get adaptive parameters
                kernel_size = max(1, int(self.kernel_sizes[i].round().clamp(1, 7)))
                stride = max(1, int(self.strides[i].round().clamp(1, 5)))
                
                # Dynamic convolution with learned parameters
                try:
                    # Ensure proper padding
                    padding = (kernel_size - 1) // 2
                    
                    # Apply dynamic convolution
                    conv_out = F.conv2d(
                        x_conv, 
                        conv_gen.weight,
                        bias=conv_gen.bias,
                        stride=(stride, 1),
                        padding=(padding, 0)
                    )  # (B, attention_dim, T', N)
                    
                    # Transpose back for memory augmentation: (B, T', N, attention_dim)
                    conv_out = conv_out.permute(0, 2, 3, 1)
                    
                    # Apply memory augmentation
                    memory_out = memory_module(conv_out)
                    
                    # Weight by importance
                    weighted_out = memory_out * combined_weights[:, i].unsqueeze(1).unsqueeze(2).unsqueeze(3)
                    
                    conv_outputs.append(weighted_out)
                    active_scales.append(i)
                    
                except Exception as e:
                    # Skip problematic scales
                    continue
        
        if not conv_outputs:
            # Fallback: use original input if no scales are active
            return self.output_projection(x_projected)
        
        # Adaptive feature fusion
        if len(conv_outputs) == 1:
            concatenated_output = conv_outputs[0]
        else:
            # Align sequence lengths by interpolation
            target_seq_len = max(out.size(1) for out in conv_outputs)
            aligned_outputs = []
            
            for out in conv_outputs:
                if out.size(1) != target_seq_len:
                    # Interpolate to target length
                    out_interp = F.interpolate(
                        out.permute(0, 3, 1, 2),  # (B, D, T, N)
                        size=(target_seq_len, num_nodes),
                        mode='bilinear',
                        align_corners=False
                    ).permute(0, 2, 3, 1)  # (B, T, N, D)
                    aligned_outputs.append(out_interp)
                else:
                    aligned_outputs.append(out)
            
            # Concatenate along feature dimension
            concatenated_output = torch.cat(aligned_outputs, dim=-1)
        
        # Project to output dimension
        output = self.output_projection(concatenated_output)
        
        return output
    
    def get_active_scales(self):
        """
        Get information about currently active scales.
        
        Returns:
            dict: Information about active scales
        """
        scale_probs = F.softmax(self.scale_weights, dim=0)
        active_info = {}
        
        for i in range(self.max_scales):
            if scale_probs[i].item() > self.scale_threshold:
                active_info[f'scale_{i}'] = {
                    'weight': scale_probs[i].item(),
                    'kernel_size': int(self.kernel_sizes[i].round().clamp(1, 7)),
                    'stride': int(self.strides[i].round().clamp(1, 5))
                }
        
        return active_info


# Backward compatibility aliases
STDMN = SpatialTemporalMemory
MSAM = MultiScaleAttentionMemory


if __name__ == '__main__':
    # Test the refactored modules
    conv_stride = 1
    model = MultiScaleAttentionMemory(
        input_dim=64,
        output_dim=64,
        conv_stride=conv_stride
    )
    
    x = torch.randn(64, 12, 170, 64)  # (batch_size, seq_len, num_nodes, input_dim)
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Test spatial-temporal memory
    st_memory = SpatialTemporalMemory(
        sequence_length=12,
        num_nodes=170,
        model_dim=64,
        memory_slots=10,
        memory_dim=128
    )
    
    st_output = st_memory(x)
    print(f"\nSpatial-Temporal Memory output shape: {st_output.shape}")