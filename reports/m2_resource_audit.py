"""M2 report resource audit; run from repository root with project Python."""
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import torch
from transformer_lab_code.model import TransformerLM


def tracked_hashes():
    paths = subprocess.check_output(['git', 'ls-files', '-z']).decode().split('\0')
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths if p and (ROOT / p).is_file()}

before = tracked_hashes()
pilot = json.loads(Path('configs/m4_pilot.json').read_text())
baseline = json.loads(Path('configs/m5_baseline.json').read_text())
assert pilot['model'] == baseline['model']
c = pilot['model']
V, D, L, H, F, T, B = (c['vocab_size'], c['d_model'], c['num_layers'], c['num_heads'], c['d_ff'], c['context_length'], pilot['training']['batch_size'])
assert (V, D, L, H, F, T, B) == (10000, 256, 4, 8, 704, 256, 8)
Dh = D // H
assert c['ffn_type'] == 'swiglu' and c['use_norm'] and not c['tie_embeddings']
torch.manual_seed(0)
model = TransformerLM(**c, device='cpu', dtype=torch.float32)
parameters = {n: {'shape': list(p.shape), 'numel': p.numel()} for n, p in model.named_parameters()}
assert not any(n.endswith('bias') for n in parameters)
assert model.token_embeddings.weight is not model.lm_head.weight
expected_block_shapes = {
    **{f'attn.{n}_proj.weight': [D, D] for n in ('q', 'k', 'v', 'output')},
    'ln1.weight': [D], 'ln2.weight': [D],
    'ffn.w1.weight': [F, D], 'ffn.w3.weight': [F, D], 'ffn.w2.weight': [D, F],
}
block_params = 4 * D * D + 3 * D * F + 2 * D
for i, block in enumerate(model.layers):
    assert {n: list(p.shape) for n, p in block.named_parameters()} == expected_block_shapes
    assert sum(p.numel() for p in block.parameters()) == block_params
assert parameters['token_embeddings.weight']['shape'] == [V, D]
assert parameters['lm_head.weight']['shape'] == [V, D]
assert parameters['ln_final.weight']['shape'] == [D]
theory_params = 2 * V * D + L * block_params + D
actual_params = sum(p.numel() for p in model.parameters())
assert theory_params == actual_params == 8333568
shared_model = TransformerLM(**{**c, 'tie_embeddings': True}, device='cpu', dtype=torch.float32)
shared_actual = sum(p.numel() for p in shared_model.parameters())
assert shared_actual == actual_params - V * D
assert shared_model.token_embeddings.weight is shared_model.lm_head.weight
flops = {
    'Q': 2*B*T*D*D, 'K': 2*B*T*D*D, 'V': 2*B*T*D*D,
    'QK_transpose': 2*B*H*T*T*Dh, 'attention_times_V': 2*B*H*T*T*Dh,
    'O': 2*B*T*D*D,
    'FFN_gate_w1': 2*B*T*D*F, 'FFN_up_w3': 2*B*T*D*F, 'FFN_down_w2': 2*B*T*F*D,
}
block_flops = sum(flops.values())
assert block_flops == 8*B*T*D*D + 4*B*T*T*D + 6*B*T*D*F
head_flops = 2*B*T*D*V
full_flops = L*block_flops + head_flops
shapes = {'Hidden States': [B,T,D], 'Q (each of Q/K/V)': [B,H,T,Dh], 'Attention Scores': [B,H,T,T], 'FFN intermediate (each)': [B,T,F], 'Logits': [B,T,V]}
activations = {}
for name, shape in shapes.items():
    count = 1
    for d in shape: count *= d
    activations[name] = {'shape': shape, 'elements': count, 'fp32_bytes': count*4, 'bf16_bytes': count*2}
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
message = subprocess.check_output(['git', 'log', '-1', '--format=%s'], text=True).strip()
assert commit == 'ad1605cea3c2817d77ceb7f69dd60ca42efaedfb'
assert tracked_hashes() == before
result = {
    'date': '2026-11-18', 'commit': commit, 'commit_message': message,
    'config_role': 'reference resource exercise, not confirmed mandated M2 config',
    'model_config': c, 'batch_size': B, 'head_dim': Dh,
    'environment': {'python': platform.python_version(), 'torch': torch.__version__, 'platform': platform.platform(), 'device': 'cpu', 'dtype': 'float32'},
    'parameter_count_theory': theory_params, 'parameter_count_actual': actual_params,
    'single_block_parameters': block_params, 'all_block_parameters': L*block_params,
    'tied_parameter_count_actual': shared_actual, 'parameter_inventory': parameters,
    'buffer_inventory': {n: {'shape': list(b.shape), 'elements': b.numel()} for n,b in model.named_buffers()},
    'flops_per_operation': flops, 'single_block_forward_matmul_flops': block_flops,
    'all_blocks_forward_matmul_flops': L*block_flops, 'lm_head_forward_matmul_flops': head_flops,
    'full_model_forward_matmul_flops': full_flops,
    'activations': activations, 'tracked_files_unchanged': True,
    'historical_tests_not_rerun': {'M1': '49 passed in 0.30s', 'M1_plus_M2': '68 passed in 0.87s'},
}
Path('reports/m2_resource_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ('parameter_inventory','buffer_inventory','historical_tests_not_rerun')}, ensure_ascii=False, indent=2))
