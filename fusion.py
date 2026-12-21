import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossModalFusion(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1, fusion_temperature=1.0, 
                 knowledge_weight=0.25, molecular_weight=0.25, 
                 smiles_weight=0.25, target_weight=0.25, fixed_weights=True):
        super().__init__()
        
        self.knowledge_proj = nn.Linear(dim, dim)
        self.molecular_proj = nn.Linear(dim, dim)
        self.smiles_proj = nn.Linear(dim, dim)
        self.target_proj = nn.Linear(dim, dim)
        
        self.self_attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim)
        )
        
        self.weight_net = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 1)
        )
        
        self.fusion_mlp = nn.Sequential(
            nn.Linear(dim * 4, dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim)
        )

        self.base_weights = {
            'knowledge': knowledge_weight,
            'molecular': molecular_weight,
            'smiles': smiles_weight,
            'target': target_weight
        }

        self.fixed_weights = fixed_weights

        self.register_buffer('knowledge_weight_param', 
                           torch.tensor([knowledge_weight], dtype=torch.float))
        self.register_buffer('molecular_weight_param', 
                           torch.tensor([molecular_weight], dtype=torch.float))
        self.register_buffer('smiles_weight_param', 
                           torch.tensor([smiles_weight], dtype=torch.float))
        self.register_buffer('target_weight_param', 
                           torch.tensor([target_weight], dtype=torch.float))
        
        self.last_weights = self.base_weights.copy()
        
        self.modality_order = ['knowledge', 'molecular', 'smiles', 'target']
        
        self.temperature = nn.Parameter(torch.ones(1) * fusion_temperature)
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, knowledge_emb, mol_emb, smiles_emb, target_emb):
        device = knowledge_emb.device
        if not all(x.device == device for x in [mol_emb, smiles_emb, target_emb]):
            raise ValueError("All input tensors must be on the same device")
            
        expected_shape = knowledge_emb.shape
        tensors = {
            'knowledge': knowledge_emb,
            'molecular': mol_emb,
            'smiles': smiles_emb,
            'target': target_emb
        }
        for name, tensor in tensors.items():
            if tensor.shape != expected_shape:
                raise ValueError(f"{name} tensor shape {tensor.shape} does not match expected shape {expected_shape}")
        
        knowledge_proj = self.knowledge_proj(knowledge_emb)
        mol_proj = self.molecular_proj(mol_emb)
        smiles_proj = self.smiles_proj(smiles_emb)
        target_proj = self.target_proj(target_emb)
        
        stacked_features = torch.stack(
            [knowledge_proj, mol_proj, smiles_proj, target_proj], 
            dim=1
        )
        
        attn_output, _ = self.self_attention(
            stacked_features,
            stacked_features,
            stacked_features
        )
        
        attn_output = self.norm1(attn_output + stacked_features)
        
        ffn_output = self.ffn(attn_output)
        ffn_output = self.norm2(ffn_output + attn_output)
        
        if self.fixed_weights:
        
            final_weights = torch.tensor(
                [[self.knowledge_weight_param[0], self.molecular_weight_param[0],
                self.smiles_weight_param[0], self.target_weight_param[0]]],
                device=device
            )
        else:
            
            modal_weights = []
            for i in range(4):
                weight = self.weight_net(ffn_output[:, i])
                modal_weights.append(weight)
            
            weights = torch.cat(modal_weights, dim=1)
            weights = torch.clamp(weights / self.temperature, min=-10.0, max=10.0)
            weights = F.softmax(weights, dim=1)
            weights = self._validate_weights(weights)
            
            base_weights = torch.tensor(
                [self.base_weights[k] for k in self.modality_order],
                device=device
            ).view(1, -1)
            
            alpha = torch.sigmoid(self.temperature)
            final_weights = (1 - alpha) * weights + alpha * base_weights
        
        weighted_features = []
        for i in range(4):
            weighted_feat = ffn_output[:, i] * final_weights[:, i].unsqueeze(-1)
            weighted_features.append(weighted_feat)
        
        concat_features = torch.cat(weighted_features, dim=1)
        fused = self.fusion_mlp(concat_features)
        
        with torch.no_grad():
            self.last_weights = {
                k: final_weights[:, i].mean().item()
                for i, k in enumerate(self.modality_order)
            }
            
            if not self.fixed_weights:
                self.knowledge_weight_param[0] = self.last_weights['knowledge']
                self.molecular_weight_param[0] = self.last_weights['molecular']
                self.smiles_weight_param[0] = self.last_weights['smiles']
                self.target_weight_param[0] = self.last_weights['target']
        
        return fused
    
    def _validate_weights(self, weights):

        if torch.isnan(weights).any():
            print("Warning: NaN weights detected, using base weights")
            return torch.tensor(
                [self.base_weights[k] for k in self.modality_order],
                device=weights.device
            ).view(1, -1)
        
        if (weights < 0).any():
            weights = F.relu(weights)
        
        weights_sum = weights.sum(dim=1, keepdim=True)
        weights = weights / (weights_sum + 1e-8)
        
        return weights

    def get_modal_weights(self):
        return self.last_weights

    def reset_weights(self):
        self.last_weights = self.base_weights.copy()
        
        with torch.no_grad():
            self.knowledge_weight_param[0] = self.base_weights['knowledge']
            self.molecular_weight_param[0] = self.base_weights['molecular']
            self.smiles_weight_param[0] = self.base_weights['smiles']
            self.target_weight_param[0] = self.base_weights['target']
            
    def update_base_weights(self, knowledge_weight=None, molecular_weight=None, 
                           smiles_weight=None, target_weight=None):
        if knowledge_weight is not None:
            self.base_weights['knowledge'] = knowledge_weight
            self.knowledge_weight_param[0] = knowledge_weight
            
        if molecular_weight is not None:
            self.base_weights['molecular'] = molecular_weight
            self.molecular_weight_param[0] = molecular_weight
            
        if smiles_weight is not None:
            self.base_weights['smiles'] = smiles_weight
            self.smiles_weight_param[0] = smiles_weight
            
        if target_weight is not None:
            self.base_weights['target'] = target_weight
            self.target_weight_param[0] = target_weight

        self.last_weights = self.base_weights.copy()