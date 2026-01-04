// Helper function to wrap long text
const wrapText = (text, maxCharsPerLine = 20) => {
    if (!text || text.length <= maxCharsPerLine) return text;
    const words = text.split(' ');
    let lines = [];
    let currentLine = '';
    
    words.forEach(word => {
        if ((currentLine + ' ' + word).trim().length <= maxCharsPerLine) {
            currentLine = (currentLine + ' ' + word).trim();
        } else {
            if (currentLine) lines.push(currentLine);
            currentLine = word;
        }
    });
    if (currentLine) lines.push(currentLine);
    
    return lines.join('<br>');
};

export { wrapText };