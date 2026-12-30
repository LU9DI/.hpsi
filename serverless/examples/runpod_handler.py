"""Example RunPod Serverless handler (deploy on YOUR account; not run by tests).

Configure on RunPod: min workers = 0 (scale-to-zero), idle timeout = your
HPSI_IDLE_TIMEOUT_S. First request after idle pays the cold start.
"""
# import runpod
# def handler(job):
#     # Serve your open-weight model (vLLM/llama.cpp) OpenAI-compatibly here.
#     return {"choices": [{"message": {"role": "assistant", "content": "..."}}]}
# runpod.serverless.start({"handler": handler})
