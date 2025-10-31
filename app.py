import base64
from io import BytesIO
from pathlib import Path
from PIL import Image

from mistral_common.protocol.instruct.messages import (
ImageURLChunk,
TextChunk,
UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_inference.generate import generate
from mistral_inference.transformer import Transformer
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


def image_to_data_url(image: Image.Image, format: str = "png") -> str:
# """Converts a PIL Image to a Base64-encoded data URL."""
    buffered = BytesIO()
    image.save(buffered, format=format)
    img_byte = buffered.getvalue()
    img_base64 = base64.b64encode(img_byte).decode("utf-8")
    return f"data:image/{format.lower()};base64,{img_base64}"


# Path to your downloaded model files
model_path = Path("./mistral_models/Pixtral")


# Initialize tokenizer and model from the local files
tokenizer = MistralTokenizer.from_file(f"{model_path}/tekken.json")
model = Transformer.from_folder(model_path)


# Load your image locally
image_path = "./004BC09243030057/CRL2.png"
try:
    image = Image.open(image_path)
except FileNotFoundError:
    print(f"Error: Image file not found at {image_path}")
exit()

# Convert the local image to a data URL [10][22]
data_url = image_to_data_url(image)

prompt = "Extract and transcribe all text visible in the image, preserving exact formatting, layout, punctuation, and capitalization."


# Create a chat completion request with the data URL
completion_request = ChatCompletionRequest(
messages=[
UserMessage(content=[ImageURLChunk(image_url=data_url), TextChunk(text=prompt)])
]
)


# Encode the request for the model
encoded = tokenizer.encode_chat_completion(completion_request)
images = encoded.images
tokens = encoded.tokens


# Generate the output text tokens
out_tokens, _ = generate(
[tokens],
model,
images=[images],
max_tokens=1024,
temperature=0.3,
eos_id=tokenizer.instruct_tokenizer.tokenizer.eos_id,
)


# Decode the tokens to text
result_text = tokenizer.decode(out_tokens[0])


print("Extracted OCR Text:\n", result_text)
