import json
import requests
from bs4 import BeautifulSoup
from pathlib import Path
import re


def clean_text(text):
    """Clean and normalize text content."""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove leading/trailing whitespace
    text = text.strip()
    return text


def scrape_gutenberg_to_markdown(url):
    """
    Scrape the Gutenberg website and convert to Markdown format.
    Maintains hierarchy with # for main title, ## for chapters/sections.
    """
    # Fetch the webpage
    response = requests.get(url)
    response.raise_for_status()
    
    # Parse HTML
    soup = BeautifulSoup(response.content, 'html.parser')
    
    markdown_content = []
    
    # Extract main title (usually in h1 or title)
    title = soup.find('h1')
    if title:
        markdown_content.append(f"# {clean_text(title.get_text())}\n")
    
    # Find the main content div (adjust selector based on the actual structure)
    # For Project Gutenberg, content is usually in a specific div
    main_content = soup.find('body')
    
    if main_content:
        # Process all divs that might be chapters
        for div in main_content.find_all(['div', 'section']):
            # Look for chapter headers (h2, h3, etc.)
            header = div.find(['h2', 'h3', 'h4'])
            if header:
                header_text = clean_text(header.get_text())
                if header_text:
                    markdown_content.append(f"\n## {header_text}\n")
            
            # Extract paragraphs within this div
            paragraphs = div.find_all('p', recursive=False)
            for p in paragraphs:
                p_text = clean_text(p.get_text())
                if p_text and len(p_text) > 10:  # Filter out very short paragraphs
                    markdown_content.append(f"{p_text}\n")
        
        # If no divs found, process all paragraphs directly
        if len(markdown_content) <= 1:
            all_headers = main_content.find_all(['h2', 'h3', 'h4'])
            all_paragraphs = main_content.find_all('p')
            
            current_section = None
            for element in main_content.find_all(['h2', 'h3', 'h4', 'p']):
                if element.name in ['h2', 'h3', 'h4']:
                    header_text = clean_text(element.get_text())
                    if header_text:
                        markdown_content.append(f"\n## {header_text}\n")
                elif element.name == 'p':
                    p_text = clean_text(element.get_text())
                    if p_text and len(p_text) > 10:
                        markdown_content.append(f"{p_text}\n")
    
    return '\n'.join(markdown_content)


def process_web_corpus():
    """Process web corpus based on metadata.json."""
    # Define paths
    project_root = Path(__file__).parent.parent.parent
    metadata_path = project_root / "data" / "corpus" / "web" / "metadata.json"
    output_dir = project_root / "data" / "corpus" / "web" / "processed"
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Process each file in metadata
    for file_info in metadata['files']:
        print(f"Processing: {file_info['file_name']}")
        url = file_info['source_path']
        
        try:
            # Scrape and convert to markdown
            markdown_content = scrape_gutenberg_to_markdown(url)
            
            # Save to file
            output_filename = file_info['file_name'].replace('.url', '.md')
            output_path = output_dir / output_filename
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(markdown_content)
            
            print(f"Saved to: {output_path}")
            
        except Exception as e:
            print(f"Error processing {file_info['file_name']}: {str(e)}")


if __name__ == "__main__":
    process_web_corpus()