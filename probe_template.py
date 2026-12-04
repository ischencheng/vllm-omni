"""CPU probe: where do the HF default and the native MiniCPM-o chat templates put the reply's start in a 2-turn prompt?"""

import sys

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("openbmb/MiniCPM-o-4_5", trust_remote_code=True)
native = open("/opt/vllm-omni/vllm_omni/transformers_utils/chat_templates/minicpmo45_native.jinja").read()
msgs = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hi there."},
    {"role": "assistant", "content": "Hello! How can I help?"},
    {"role": "user", "content": "Tell me a fact."},
]
for name, tpl in (("hf-default", None), ("native", native)):
    for kw in ({}, {"use_tts_template": True}, {"use_tts_template": True, "enable_thinking": False}):
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, chat_template=tpl, **kw)
            print(f"== {name} {kw}\n{text!r}\n", flush=True)
        except Exception as e:
            print(f"== {name} {kw} FAILED {e!r}", flush=True)
sys.exit(0)
