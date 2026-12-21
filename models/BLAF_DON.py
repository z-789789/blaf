import torch
from torch import nn
from einops import rearrange
from torch.nn.functional import scaled_dot_product_attention

class BiLatentAttn(nn.Module):
    def __init__(self, num_channels_input, num_channels_per_head, num_heads, dropout=0.):
        super().__init__()
        self.ln_latents = nn.LayerNorm(num_channels_input)
        self.ln_sensors = nn.LayerNorm(num_channels_input)

        self.latents2r = nn.Linear(num_channels_input, num_channels_per_head*num_heads)
        self.sensors2r = nn.Linear(num_channels_input, num_channels_per_head*num_heads)
        self.latents2v = nn.Linear(num_channels_input, num_channels_per_head*num_heads)
        self.sensors2v = nn.Linear(num_channels_input, num_channels_per_head*num_heads)

        self.proj_latents = nn.Linear(num_channels_per_head*num_heads, num_channels_input)
        self.proj_sensors = nn.Linear(num_channels_per_head*num_heads, num_channels_input)

        self.num_channels_per_head = num_channels_per_head
        self.num_heads = num_heads

    def forward(self, x_latents, x_sensors):
        B_, N_latents, dim_latents = x_latents.shape
        B, N_sensors, dim_sensors = x_sensors.shape

        x_latents = self.ln_latents(x_latents)
        x_sensors = self.ln_sensors(x_sensors)

        k_latents = self.latents2r(x_latents)
        k_sensors = self.sensors2r(x_sensors)
        v_latents = self.latents2v(x_latents)
        v_sensors = self.sensors2v(x_sensors)

        k_latents = k_latents.reshape(B_,N_latents, self.num_heads, self.num_channels_per_head).permute(0, 2, 1, 3)
        k_sensors = k_sensors.reshape(B, N_sensors, self.num_heads, self.num_channels_per_head).permute(0, 2, 1, 3)

        v_latents = v_latents.reshape(B_,N_latents, self.num_heads, self.num_channels_per_head).permute(0, 2, 1, 3)
        v_sensors = v_sensors.reshape(B, N_sensors, self.num_heads, self.num_channels_per_head).permute(0, 2, 1, 3)

        attn = (k_latents @ k_sensors.transpose(-2, -1)) / (self.num_channels_per_head ** 0.5)
        attn_T = attn.transpose(-2, -1)

        attn = attn.softmax(-1)
        attn_T = attn_T.softmax(-1)

        x_latents = (attn @ v_sensors).transpose(1, 2).reshape(B, N_latents, -1)
        x_sensors = (attn_T @ v_latents).transpose(1, 2).reshape(B, N_sensors, -1)

        return x_latents, x_sensors

class MLP(nn.Module):
    def __init__(self, num_channels, dropout=0.):
        super().__init__()
        self.network = nn.Sequential(
                                    nn.LayerNorm(num_channels),
                                    nn.Linear(num_channels, num_channels),
                                    nn.GELU(),
                                    nn.Linear(num_channels, num_channels),
                                    nn.Dropout(p=dropout)
                                    )
    def forward(self, x):
        x = self.network(x)
        return x
    
class BiLatentAttnBlock(nn.Module):
    def __init__(self, num_channels_input, num_channels_per_head, num_heads, dropout=0.):
        super().__init__()
        self.bi_attn = BiLatentAttn(num_channels_input, num_channels_per_head, num_heads, dropout)
        self.mlp_latents = MLP(num_channels_input, dropout)
        self.mlp_sensors = MLP(num_channels_input, dropout)

    def forward(self, x_latents, x_sensors):
        x_lat, x_sen = self.bi_attn(x_latents, x_sensors)
        x_latents = x_lat + x_latents
        x_sensors = x_sen + x_sensors
        
        x_latents = self.mlp_latents(x_latents) + x_latents
        x_sensors = self.mlp_sensors(x_sensors) + x_sensors
        
        return x_latents, x_sensors
    
class SelfAttentionLayer(nn.Module):
    def __init__(self, num_channels, num_channels_per_head, num_heads, dropout):
        super().__init__()

        self.norm = nn.LayerNorm(num_channels)

        self.num_heads = num_heads
        inner_dim = num_heads * num_channels_per_head
        self.to_qkv = nn.Linear(num_channels, inner_dim*3)
        self.dropout = dropout
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, num_channels), nn.Dropout(dropout)
        )

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads), qkv)
        out = scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out
        
class SelfAttentionBlock(nn.Module):
    def __init__(self, num_channels_input, num_channels_per_head, num_heads, dropout=0.):
        super().__init__()
        self.attention = SelfAttentionLayer(num_channels_input, num_channels_per_head, num_heads, dropout)
        self.mlp = MLP(num_channels_input, dropout)
    
    def forward(self, x):
        x = x + self.attention(x)
        x = x + self.mlp(x)
        return x

class WholeBlock(nn.Module):
    def __init__(self, num_channels_input, num_channels_per_head, num_heads, dropout=0.):
        super().__init__()
        self.bi_ca = BiLatentAttnBlock(num_channels_input, num_channels_per_head, num_heads, dropout)
        self.sa = SelfAttentionBlock(num_channels_input, num_channels_per_head, num_heads, dropout)

    def forward(self, x_latents, x_sensors):
        x_latents, x_sensors = self.bi_ca(x_latents, x_sensors)
        x_latents = self.sa(x_latents)

        return x_latents, x_sensors
    
class CrossAttentionLayer(nn.Module):
    def __init__(self, num_channels_input, num_channels_per_head, num_heads, dropout=0.):
        super().__init__()
        self.q_norm = nn.LayerNorm(num_channels_input)
        self.kv_norm = nn.LayerNorm(num_channels_input)
        self.num_heads = num_heads
        inner_dim = num_channels_per_head*num_heads
        self.to_q = nn.Linear(num_channels_input, inner_dim)
        self.to_kv = nn.Linear(num_channels_input, inner_dim*2)
        self.dropout = dropout
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, num_channels_input), nn.Dropout(dropout)
        )

    def forward(self, x, s):
        
        q = self.to_q(self.q_norm(x))
        kv = self.to_kv(self.kv_norm(s))
        kv = kv.chunk(2, dim=-1)
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.num_heads)
        k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads), kv)
        out = scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out

class CrossAttentionBlock(nn.Module):
    def __init__(self, num_channels_input, num_channels_per_head, num_heads, dropout=0.):
        super().__init__()
        self.attention = CrossAttentionLayer(num_channels_input, num_channels_per_head, num_heads, dropout=0.)
        self.mlp = MLP(num_channels_input, dropout)

    def forward(self, x, s):
        x = x + self.attention(x, s)
        x = x + self.mlp(x)
        return x
    
class Encoder(nn.Module):
    def __init__(self, num_channels_pos_emb, num_channels_input, num_channels_per_head, num_heads, dropout=0., depth=4):
        super().__init__()
        self.proj = nn.Linear(num_channels_pos_emb, num_channels_input)
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(WholeBlock(num_channels_input, num_channels_per_head, num_heads, dropout))
        self.last = CrossAttentionBlock(num_channels_input, num_channels_per_head, num_heads, dropout)

    def forward(self, x_latents, x_sensors):
        x_sensors = self.proj(x_sensors)
        for block in self.blocks:
            x_latents, x_sensors = block(x_latents, x_sensors)
        x_latents = self.last(x_latents, x_sensors)

        return x_latents
    
class Decoder(nn.Module):
    def __init__(self, num_channels_pos_emb, num_channels_input, num_latents):
        super().__init__()

        self.pos_to_weight = nn.Sequential(
            nn.Linear(num_channels_pos_emb, num_latents),
            nn.GELU(),
            nn.Linear(num_latents, num_latents),
        )

        self.to_output = nn.Sequential(
            nn.LayerNorm(num_channels_input),
            nn.Linear(num_channels_input, num_channels_input//2),
            nn.GELU(),
            nn.Linear(num_channels_input//2, 1)
        )

    def forward(self, pos_emb, latents):
        weights = self.pos_to_weight(pos_emb)
        merged_feat = torch.bmm(weights, latents)
        output = self.to_output(merged_feat)

        return output
    
class Model(nn.Module):
    def __init__(self, 
                 num_channels_pos_emb, 
                 num_latents, 
                 num_channels_input_enc, num_channels_per_head_enc, num_heads_enc, depth_enc,
                 num_channels_input_dec, num_channels_per_head_dec, num_heads_dec, dropout=0.):
        super().__init__()

        self.latents = nn.Parameter(torch.randn(1, num_latents, num_channels_input_enc))
        with torch.no_grad():
            self.latents.normal_(0.0, 0.02).clamp_(-2.0, 2.0)

        self.encoder = Encoder(num_channels_pos_emb+1,
                               num_channels_input_enc, 
                               num_channels_per_head_enc, 
                               num_heads_enc, 
                               dropout, 
                               depth_enc)
        self.decoder = Decoder(num_channels_pos_emb,
                               num_channels_input_dec, 
                               num_latents)
        
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        self.num_params = sum(p.numel() for p in model_parameters)
        print(f'\nThe model has {self.num_params} params \n')

    def forward(self, x_sensors, x_query_coords):
        x_latents = self.encoder(self.latents, x_sensors)
        outputs = self.decoder(x_query_coords, x_latents)
        return outputs
    