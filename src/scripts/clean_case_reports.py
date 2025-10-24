import re
from pathlib import Path

def clean_case_reports(input_file, output_file):
    """
    Clean the case reports markdown file:
    1. Extract only content between # Keywords sections (the actual cases)
    2. Change ## Keywords to # Keywords
    3. Remove ## Further Reading sections and their content
    4. Keep ## Key Points, ## Case Report, and ## Case sections
    """
    
    with open(input_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Find the first occurrence of ## Keywords
    first_keywords_match = re.search(r'## Keywords', content)
    
    if not first_keywords_match:
        print("Warning: No ## Keywords sections found!")
        return
    
    # Extract content starting from the first ## Keywords
    content_from_first_case = content[first_keywords_match.start():]
    
    # Remove ## Further Reading sections and their content
    # Pattern: ## Further Reading until the next ## or end
    content_from_first_case = re.sub(
        r'## Further Reading.*?(?=\n##|\Z)', 
        '', 
        content_from_first_case, 
        flags=re.DOTALL
    )
    
    # Change ## Keywords to # Keywords
    cleaned_content = content_from_first_case.replace('## Keywords', '# Keywords')
    
    # Clean up multiple newlines (more than 2)
    cleaned_content = re.sub(r'\n{3,}', '\n\n', cleaned_content)
    
    # Write to output file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(cleaned_content)
    
    print(f"✓ Cleaned file saved to: {output_file}")
    
    # Count how many cases were extracted
    case_count = cleaned_content.count('# Keywords')
    print(f"✓ Extracted {case_count} cases")

if __name__ == "__main__":
    # Define paths
    project_root = Path(__file__).parent.parent.parent
    input_file = project_root / "data" / "processed" / "case-studies" / "textbook" / "Paediatric_Infectious_Diseases_Guide.md"
    output_file = project_root / "data" / "processed" / "case-studies" / "textbook" / "Paediatric_Infectious_Diseases_Guide_cleaned.md"
    
    # Process the file
    clean_case_reports(input_file, output_file)