"""Build a tiny, randomly initialised Qwen-VL (no download) for CPU smoke tests.
Usage: python tools/make_tiny_qwen.py qwen3 /tmp/tiny/qwen3"""
import sys, json, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast
from d2u.synth import make_sample
from d2u import vlm
arch = sys.argv[1]  # qwen3 | qwen25
out = sys.argv[2] if len(sys.argv) > 2 else f"/tmp/tiny/{arch}"
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
corpus = [make_sample(i)["svg"] for i in range(200)] + [vlm.SVG_PROMPT, "user assistant system yes no A B C mm"]
tk = Tokenizer(models.BPE(unk_token=None, byte_fallback=False))
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
tok.add_special_tokens({"additional_special_tokens": SPECIAL[1:]})
tmpl = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{% if m['content'] is string %}{{ m['content'] }}{% else %}"
        "{% for c in m['content'] %}{% if c['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c['text'] }}{% endif %}{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
tok.chat_template = tmpl
ids = {t: tok.convert_tokens_to_ids(t) for t in SPECIAL}
V = len(tok)
import torch
if arch == "qwen3":
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration as M, Qwen3VLProcessor as P
    from transformers import Qwen2VLImageProcessorFast as IP, Qwen3VLVideoProcessor as VP
    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True},
                         max_position_embeddings=4096, tie_word_embeddings=True),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=16,
                           spatial_merge_size=2, temporal_patch_size=2, deepstack_visual_indexes=[0], num_position_embeddings=256),
        image_token_id=ids["<|image_pad|>"], video_token_id=ids["<|video_pad|>"], vision_start_token_id=ids["<|vision_start|>"],
        vision_end_token_id=ids["<|vision_end|>"], tie_word_embeddings=True)
    ip = IP(patch_size=16, merge_size=2, temporal_patch_size=2, size={"shortest_edge": 64*64, "longest_edge": 512*512})
    vp = VP()
else:
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration as M, Qwen2_5_VLProcessor as P
    from transformers import Qwen2VLImageProcessorFast as IP, Qwen2VLVideoProcessor as VP
    cfg = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}, max_position_embeddings=4096),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=14,
                           spatial_merge_size=2, temporal_patch_size=2, window_size=56, fullatt_block_indexes=[1]),
        image_token_id=ids["<|image_pad|>"], video_token_id=ids["<|video_pad|>"], vision_start_token_id=ids["<|vision_start|>"])
    ip = IP(patch_size=14, merge_size=2, temporal_patch_size=2)
    vp = VP()
torch.manual_seed(0)
m = M(cfg)
m.generation_config.eos_token_id = ids["<|im_end|>"]
m.generation_config.pad_token_id = ids["<|endoftext|>"]
m.save_pretrained(out)
P(image_processor=ip, tokenizer=tok, video_processor=vp, chat_template=tmpl).save_pretrained(out)
print("saved", out, sum(p.numel() for p in m.parameters()))
