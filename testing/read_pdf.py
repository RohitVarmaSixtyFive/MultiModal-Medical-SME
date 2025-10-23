import fitz  

def convert_pdf_to_txt(pdf_path, txt_path):
    """
    Extracts text from a PDF and saves it to a .txt file.

    Args:
        pdf_path (str): The full path to the input PDF file.
        txt_path (str): The full path where the output .txt file will be saved.
    
    Returns:
        bool: True if successful, False otherwise.
    """
    try:
        # Open the source PDF file
        doc = fitz.open(pdf_path)
        full_text = ""

        # Iterate through each page and extract text
        for page in doc:
            full_text += page.get_text()
        
        doc.close()

        # Open the destination .txt file and write the text
        with open(txt_path, 'w', encoding='utf-8') as txt_file:
            txt_file.write(full_text)
        
        print(f"Successfully converted '{pdf_path}' to '{txt_path}'")
        return True

    except Exception as e:
        print(f"An error occurred: {e}")
        return False


input_pdf1 = "data/Introduction to Human Disease Pathophysiology.pdf"
output_txt1 = "database/Introduction to Human Disease Pathophysiology.txt"

input_pdf2 = "data/Paediatric Infectious Diseases Guide.pdf"
output_txt2 = "database/Paediatric Infectious Diseases Guide.txt"

input_pdf3 = "data/Standard Treatment Guidelines.pdf"
output_txt3 = "database/Standard Treatment Guidelines.txt"

input_list = [(input_pdf1, output_txt1),
              (input_pdf2, output_txt2),
              (input_pdf3, output_txt3)]

for item in input_list:
    input_pdf = item[0]
    output_txt = item[1]
    convert_pdf_to_txt(input_pdf, output_txt)