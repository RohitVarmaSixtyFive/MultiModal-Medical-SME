import re

def clean_case_reports_book(input_content: str) -> str:
    """
    Clean the case reports markdown file:
    1. Extract only content between # Keywords sections (the actual cases)
    2. Change ## Keywords to # Keywords
    3. Remove ## Further Reading sections and their content
    4. Keep ## Key Points, ## Case Report, and ## Case sections
    """
    
    # Find the first occurrence of ## Keywords
    first_keywords_match = re.search(r'## Keywords', input_content)

    if not first_keywords_match:
        print("Warning: No ## Keywords sections found!")
        return
    
    # Extract content starting from the first ## Keywords
    content_from_first_case = input_content[first_keywords_match.start():]

    # Remove ## Further Reading sections and their content
    content_from_first_case = re.sub(
        r'## Further Reading.*?(?=\n##|\Z)', 
        '', 
        content_from_first_case, 
        flags=re.DOTALL
    )

    # remove all <!-- --> comments
    content_from_first_case = re.sub(r'<!--.*?-->', '', content_from_first_case, flags=re.DOTALL)
    
    # Change ## Keywords to # Keywords (case separation)
    cleaned_content = content_from_first_case.replace('## Keywords', '# Keywords')
    cleaned_content = re.sub(r'\n{3,}', '\n\n', cleaned_content)

    return cleaned_content


def clean_case_reports_IDCases(input_content: str) -> str:
    """
    Clean the IDCases markdown file:
    1. Extract only content between ## Introduction and ## References sections
    2. Remove sections like ## Conflict of Interest, ## Funding, etc.
    3. Change ## Case report to # Case report
    """
    input_content = re.sub(r'<!--.*?-->', '', input_content, flags=re.DOTALL)

    # Find the first occurrence of ## Introduction
    first_keywords_match = re.search(r'## Introduction', input_content)

    if not first_keywords_match:
        print("Warning: No ## Introduction sections found!")
        return
    
    # Extract content starting from the first ## Introduction
    content_from_first_case = input_content[first_keywords_match.start():]
    
    all_sections = re.findall(r'## (.*?)\n', content_from_first_case)
    sections_to_remove = []
    sections_to_keep = [
        'Introduction',
        'Case',
        'Fig',
        'Discussion',
        'Conclusion',
        'Abstract',
        'Background',
        'IDCases',
        'Keywords']
    
    cleaned_sections_to_keep = [sec_keep.lower().replace(' ', '') for sec_keep in sections_to_keep]

    for section in all_sections:
        cleaned_section = section.lower().replace(' ', '')
        if not any(sec_keep in cleaned_section for sec_keep in cleaned_sections_to_keep):
            sections_to_remove.append("## " + section)

    for section in sections_to_remove:
        content_from_first_case = re.sub(
            section + r'.*?(?=\n##|\Z)', 
            '', 
            content_from_first_case, 
            flags=re.DOTALL
        )

    # Change ## Introduction to # Introduction (case separation)
    cleaned_content = content_from_first_case.replace('## Introduction', '# Introduction')
    cleaned_content = re.sub(r'\n{3,}', '\n\n', cleaned_content)

    return cleaned_content
