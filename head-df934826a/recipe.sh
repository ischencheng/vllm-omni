vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5_turn_chunked.yaml \
  --chat-template vllm_omni/transformers_utils/chat_templates/minicpmo45_native.jinja \
  --chat-template-content-format openai

curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openbmb/MiniCPM-o-4_5",
    "messages": [{"role": "user", "content": "Tell me a short story about a lighthouse keeper."}],
    "modalities": ["text", "audio"],
    "stream": true,
    "chat_template_kwargs": {"use_tts_template": true}
  }'
