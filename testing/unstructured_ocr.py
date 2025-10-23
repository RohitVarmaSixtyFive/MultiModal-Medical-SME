import os
import json
from unstructured.partition.pdf import partition_pdf
from unstructured.staging.base import elements_to_json

source = "data/Infectious Diseases Sample Exam.pdf"

output_dir = "database_ocr"
images_dir = os.path.join(output_dir, "images")
os.makedirs(images_dir, exist_ok=True)

elements = partition_pdf(
    filename=source,
    strategy="hi_res",                         
    extract_images_in_pdf=True,                
    extract_image_block_types=["Image", "Table"],
    extract_image_block_to_payload=False,   
    extract_image_block_output_dir=images_dir, 
)

elements_json = elements_to_json(elements)

json_path = os.path.join(output_dir, "elements_unstruct.json")
with open(json_path, "w", encoding="utf-8") as f:
    f.write(elements_json)

print(f"✅ Saved elements JSON to: {json_path}")
print(f"🖼️ Extracted images saved in: {images_dir}")
