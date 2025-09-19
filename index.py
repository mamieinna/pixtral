# from unsloth import FastVisionModel
# from transformers import AutoProcessor
# from PIL import Image
# import torch

# # Path to your downloaded model
# model_folder = "./pixtral-4bit"
# processor = AutoProcessor.from_pretrained(model_folder)

# processor.num_additional_image_tokens = 1

# # Unpack model and tokenizer here
# model, tokenizer = FastVisionModel.from_pretrained(
#     model_folder,
#     load_in_4bit=True,
#     device_map="auto"
# )

# model.eval()  # Call eval only on the model object


# prompt = "Extract text from this image"
# image_path = "004BC09243030057/CRL1.png"

# messages = [
#     {
#         "role": "user",
#         "content": [
#             {"type": "text", "text": prompt},
#             {"type": "image_path", "image_path": image_path}
#         ]
#     }
# ]

# def extract_text_with_messages(messages):
#     image = Image.open(messages[0]["content"][1]["image_path"]).convert("RGB")
        
#     patch_size = model.config.vision_config.patch_size
#     width, height = image.size
#     new_width = (width // patch_size) * patch_size
#     new_height = (height // patch_size) * patch_size
#     image = image.resize((new_width, new_height))

#     #image = Image.open(image_path).convert("RGB")
#     #patch_size = 16
#     #width, height = image.size

#     #new_width, new_height = (width // patch_size) , (height // patch_size)
#     #image = image.resize((new_width, new_height))
#     print(f"Image size: {image.size}, mode: {image.mode}")
    
#     prompt = "Extract text from this image"
    
#     inputs = processor(text=prompt, images=image, return_tensors="pt").to(model.device)
#     with torch.no_grad():
#         generated_ids = model.generate(**inputs, max_length=4096, use_cache=False)
        
#     extracted_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
#     return extracted_text

# ocr_text = extract_text_with_messages(messages)
# print("Extracted OCR Text:\n", ocr_text)

# (pixenv) [hdfcbank@hbl-gcp-inno-app-instance3 pixtral]$ cat test.py 
# from transformers import AutoModelForImageTextToText, BitsAndBytesConfig, LlavaForConditionalGeneration, AutoProcessor
# import torch
# from PIL import Image

# # bnb_config = BitsAndBytesConfig(
# #     load_in_4bit=True,
# #     bnb_4bit_quant_type="nf4",
# #     bnb_4bit_compute_dtype=torch.float16,
# # )
# model_path = "pixtral-4bit"
# image_path = "004BC09243030057/CRL1.png"
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.float16)
# # LlavaForConditionalGeneration.from_pretrained(
# #     model_path,
# #     # quantization_config=bnb_config,
# #     device_map="auto"
# # )
# processor = AutoProcessor.from_pretrained(model_path)

# image = Image.open(image_path).convert("RGB")
# prompt = "Extract the text precisely from this image."

# messages = [
#     {
#         "role": "user",
#         "content": [
#             {"type": "text", "text": prompt},
#             {"type": "image_path", "image_path": image_path}
#         ],
#     }
# ]

# inputs = processor.apply_chat_template(
#     messages,
#     add_generation_prompt=True,
#     tokenize=True,
#     return_tensors="pt"
# ).to(model.device)

# outputs = model.generate(**inputs, max_new_tokens=512)
# response_text = processor.batch_decode(outputs, skip_special_tokens=True)[0]

# print("Extracted Text:")
# print(response_text)

from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
import torch
from PIL import Image

model_path = "pixtral-4bit"
image_path = "004BC09243030057/CRL1.png"
config = AutoConfig.from_pretrained(model_path)
config.quantization_config = None  # disable quantization config explicitly

model = AutoModelForImageTextToText.from_pretrained(model_path, config=config, dtype=torch.float16, device_map=None)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)
model.eval()

processor = AutoProcessor.from_pretrained(model_path)
image = Image.open(image_path).convert("RGB")
prompt = "Extract the text precisely from this image."

messages = [
    {"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_path", "image_path": image_path}
    ]},
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_tensors="pt"
).to(device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=512)

response_text = processor.batch_decode(outputs, skip_special_tokens=True)[0]
print("Extracted Text:")
print(response_text)
