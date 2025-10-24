import os
import json

dir = "IDCases"
metadata = {
  "files": [
    {
      "file_name": "Paediatric_Infectious_Diseases_Guide.pdf",
      "source_path": "data/corpus/case-studies/Paediatric_Infectious_Diseases_Guide.pdf",
      "source_type": "case-studies/books",
      "extract_images": False,
      "metadata": {
        "subject": "Pediatric Infectious Disease",
        "source": "Paediatric Infectious Diseases Guide Textbook",
        "publication_date": "2023-02-15",
        "context": "A list of case studies on various pediatric infectious diseases."
      }
    }
  ]
}

for file in os.listdir(dir):
    filename = file.split(".")[0]
    metadata["files"].append({
        "file_name": f"IDCases/{file}",
        "source_path": f"data/corpus/case-studies/IDCases/{file}",
        "source_type": "case-studies",
        "extract_images": False,
        "metadata": {
            "source": "IDCases Journal",
        }
    })

with open("metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)
