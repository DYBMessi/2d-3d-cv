"""Local Transformers endpoint for the 4-bit vision-language profile."""

import base64
from io import BytesIO

from PIL import Image

from .config import Profile


def _messages(messages: list[dict], image_side: int) -> list[dict]:
    converted = []
    for message in messages:
        parts = []
        for item in message['content']:
            if item['type'] == 'image_url':
                header, encoded = item['image_url']['url'].split(',', 1)
                if not header.startswith('data:image/') or not header.endswith(';base64'):
                    raise ValueError('Expected an embedded image')
                with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as source:
                    image = source.convert('RGB')
                image.thumbnail((image_side, image_side), Image.Resampling.LANCZOS)
                parts.append({'type': 'image', 'image': image})
            else:
                parts.append(item)
        converted.append({'role': message['role'], 'content': parts})
    return converted


def serve_quantized(profile: Profile, fraction: float, host: str, port: int) -> None:
    import bitsandbytes as bnb
    from fastapi import FastAPI, HTTPException
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    import uvicorn

    torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    dtype = getattr(torch, profile.vlm_dtype)
    processor = AutoProcessor.from_pretrained(profile.vlm_model, revision=profile.vlm_revision)
    model = AutoModelForImageTextToText.from_pretrained(
        profile.vlm_model,
        revision=profile.vlm_revision,
        dtype=dtype,
        device_map={'': 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
        ),
    ).eval()
    quantized = sum(isinstance(layer, bnb.nn.Linear4bit) for layer in model.modules())
    if quantized == 0:
        raise RuntimeError('The model did not load any 4-bit linear layers')
    print(f'Loaded {profile.vlm_model} with {quantized} 4-bit linear layers on cuda:0.', flush=True)
    app = FastAPI(title='Local quantized vision-language model')

    @app.get('/health')
    def health():
        return {'status': 'ready', 'model': profile.vlm_model, 'linear_4bit_layers': quantized}

    @app.post('/v1/chat/completions')
    async def completions(body: dict):
        if body.get('model') != profile.vlm_model:
            raise HTTPException(404, 'Unknown model')
        try:
            messages = _messages(body['messages'], profile.vlm_image_side)
            count = min(profile.vlm_max_tokens, int(body.get('max_tokens', profile.vlm_max_tokens)))
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt',
            )
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise HTTPException(400, str(error)) from error
        prompt_tokens = inputs['input_ids'].shape[1]
        count = min(count, profile.vlm_context - prompt_tokens)
        if count < 1:
            raise HTTPException(400, 'Request exceeds the model token budget')
        inputs = inputs.to('cuda:0')
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=count, do_sample=False)
        text = processor.batch_decode(output[:, prompt_tokens:], skip_special_tokens=True)[0]
        return {'choices': [{'message': {'content': text}}]}

    uvicorn.run(app, host=host, port=port, workers=1)
