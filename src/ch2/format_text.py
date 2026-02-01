
class FormatText():

    def __init__(self, width):
        self.width = width

        
    def wrap_text(self, text):
        lines = []
        while len(text) > self.width:
            split_index = text.rfind(' ', 0, self.width)
            if split_index == -1:
                split_index = width
                
            lines.append(text[:split_index])
            text = text[split_index:].strip()
        lines.append(text)
        format_str = '\n'.join(lines)
        return format_str

    
