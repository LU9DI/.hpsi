"""Example Modal worker (deploy on YOUR account; not run by tests).

modal deploy examples/modal_app.py   # only when you choose to, on your key
Scale-to-zero: scaledown_window = idle timeout in seconds.
"""
# import modal
# app = modal.App("hpsi-serverless")
# @app.function(gpu="T4", scaledown_window=60)  # idle_timeout -> scale to zero
# @modal.web_endpoint(method="POST")
# def chat(payload: dict):
#     # Serve your open-weight model (vLLM/llama.cpp) OpenAI-compatibly here.
#     return {"choices": [{"message": {"role": "assistant", "content": "..."}}]}
