#!/usr/bin/env python3
"""
Convert markdown file to PDF using weasyprint (clean version without emojis)
"""
import markdown
from weasyprint import HTML, CSS
from weasyprint.text.fonts import FontConfiguration
import os
import re

def remove_emojis(text):
    """Remove emojis from text"""
    # Emoji pattern - covers most common emojis
    emoji_pattern = re.compile("["
        u"\U0001F600-\U0001F64F"  # emoticons
        u"\U0001F300-\U0001F5FF"  # symbols & pictographs
        u"\U0001F680-\U0001F6FF"  # transport & map symbols
        u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        u"\U0001F900-\U0001F9FF"  # supplemental symbols
        u"\U00002600-\U000026FF"  # miscellaneous symbols
        u"\U00002700-\U000027BF"  # dingbats
        "]+", flags=re.UNICODE)
    
    return emoji_pattern.sub(r'', text)

def markdown_to_pdf(md_file, pdf_file):
    """Convert markdown file to PDF"""
    try:
        # Read markdown file
        with open(md_file, 'r', encoding='utf-8') as f:
            md_content = f.read()
        
        # Remove any remaining emojis
        md_content = remove_emojis(md_content)
        
        # Convert markdown to HTML
        html_content = markdown.markdown(
            md_content, 
            extensions=['tables', 'toc', 'codehilite', 'fenced_code']
        )
        
        # Add CSS styling for better PDF appearance
        css_styles = """
        <style>
        body {
            font-family: 'Arial', sans-serif;
            line-height: 1.6;
            margin: 40px;
            color: #333;
        }
        h1 {
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
            page-break-before: always;
        }
        h1:first-child {
            page-break-before: avoid;
        }
        h2 {
            color: #34495e;
            border-bottom: 2px solid #ecf0f1;
            padding-bottom: 5px;
            margin-top: 30px;
        }
        h3 {
            color: #7f8c8d;
            margin-top: 25px;
        }
        code {
            background-color: #f8f9fa;
            padding: 2px 4px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
        }
        pre {
            background-color: #f4f4f4;
            border: 1px solid #ddd;
            border-radius: 5px;
            padding: 15px;
            overflow-x: auto;
            page-break-inside: avoid;
        }
        table {
            border-collapse: collapse;
            width: 100%;
            margin: 20px 0;
        }
        th, td {
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }
        th {
            background-color: #f2f2f2;
            font-weight: bold;
        }
        blockquote {
            border-left: 4px solid #3498db;
            margin: 20px 0;
            padding: 10px 20px;
            background-color: #f8f9fa;
        }
        .toc {
            background-color: #f8f9fa;
            border: 1px solid #dee2e6;
            border-radius: 5px;
            padding: 20px;
            margin: 20px 0;
        }
        @page {
            margin: 2cm;
            @bottom-right {
                content: "Page " counter(page) " of " counter(pages);
                font-size: 10px;
                color: #666;
            }
        }
        </style>
        """
        
        # Combine CSS and HTML
        full_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>AI Disease Prediction System - Implementation Plan</title>
            {css_styles}
        </head>
        <body>
            {html_content}
        </body>
        </html>
        """
        
        # Create PDF
        font_config = FontConfiguration()
        html_doc = HTML(string=full_html)
        html_doc.write_pdf(pdf_file, font_config=font_config)
        
        print(f"Successfully converted {md_file} to {pdf_file}")
        return True
        
    except Exception as e:
        print(f"Error converting markdown to PDF: {str(e)}")
        return False

if __name__ == "__main__":
    md_file = "/app/PROJECT_IMPLEMENTATION_PLAN.md"
    pdf_file = "/app/PROJECT_IMPLEMENTATION_PLAN.pdf"
    
    if os.path.exists(md_file):
        success = markdown_to_pdf(md_file, pdf_file)
        if success and os.path.exists(pdf_file):
            file_size = os.path.getsize(pdf_file)
            print(f"PDF created successfully: {pdf_file}")
            print(f"File size: {file_size / 1024:.1f} KB")
        else:
            print("PDF creation failed")
    else:
        print(f"Markdown file not found: {md_file}")