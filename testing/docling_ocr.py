from docling.document_converter import DocumentConverter

source = "data/Paediatric Infectious Diseases Guide.pdf" 
converter = DocumentConverter()
result = converter.convert(source)
doc = result.document

output = doc.export_to_markdown()
output_path = "database_ocr/Paediatric_Infectious_Diseases_Guide.md"
with open(output_path, "w", encoding="utf-8") as f:
    f.write(output)


