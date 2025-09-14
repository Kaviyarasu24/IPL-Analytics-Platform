#!/usr/bin/env python3
"""
Script to fix the deprecated use_container_width parameter in Streamlit app
"""

def fix_container_width():
    # Read the file
    with open('app.py', 'r', encoding='utf-8') as file:
        content = file.read()
    
    # Replace use_container_width=True with width='stretch'
    content = content.replace('use_container_width=True', "width='stretch'")
    
    # Replace use_container_width=False with width='content' (if any exist)
    content = content.replace('use_container_width=False', "width='content'")
    
    # Write the file back
    with open('app.py', 'w', encoding='utf-8') as file:
        file.write(content)
    
    print("✅ Fixed all use_container_width parameters in app.py")
    print("   use_container_width=True  → width='stretch'")
    print("   use_container_width=False → width='content'")

if __name__ == "__main__":
    fix_container_width()