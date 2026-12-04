"""CPU probe: render the Sage-Interaction and Realtime-Venus checkpoints' own chat templates on a two-turn prompt."""

import sys

from transformers import AutoTokenizer

msgs = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hi there."},
    {"role": "assistant", "content": "Hello! How can I help?"},
    {"role": "user", "content": "Tell me a fact."},
]
for repo in ("internlm/Sage-Interaction", "inclusionAI/Realtime-Venus"):
    try:
        tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    except Exception as e:
        print(f"== {repo} tokenizer FAILED {e!r}"[:400], flush=True)
        continue
    for kw in ({}, {"use_tts_template": True}, {"use_tts_template": True, "enable_thinking": False}):
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
            print(f"== {repo} {kw}\n{text[-160:]!r}\n", flush=True)
        except Exception as e:
            print(f"== {repo} {kw} FAILED {e!r}"[:400], flush=True)
sys.exit(0)
