const canvas = document.getElementById('drawCanvas');
const ctx = canvas.getContext('2d');
const brushSize = document.getElementById('brushSize');
const undoBtn = document.getElementById('undoBtn');
const clearBtn = document.getElementById('clearBtn');
const solveBtn = document.getElementById('solveBtn');
const resultPlaceholder = document.getElementById('resultPlaceholder');
const resultContent = document.getElementById('resultContent');
const expressionOutput = document.getElementById('expressionOutput');
const resultOutput = document.getElementById('resultOutput');
const loadingIndicator = document.getElementById('loadingIndicator');
const errorMsg = document.getElementById('errorMsg');

let isDrawing = false;
let strokes = []; // Array of strokes for undo
let currentStroke = [];

// Initialize Canvas (Dark background for UI)
function initCanvas() {
    ctx.fillStyle = '#161b22';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}
initCanvas();

// Helper to get mouse/touch position
function getPos(evt) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    let clientX, clientY;
    if (evt.touches) {
        clientX = evt.touches[0].clientX;
        clientY = evt.touches[0].clientY;
    } else {
        clientX = evt.clientX;
        clientY = evt.clientY;
    }
    
    return {
        x: (clientX - rect.left) * scaleX,
        y: (clientY - rect.top) * scaleY
    };
}

// Drawing Logic
function startDrawing(e) {
    e.preventDefault();
    isDrawing = true;
    currentStroke = [];
    const pos = getPos(e);
    currentStroke.push(pos);
    
    ctx.beginPath();
    ctx.moveTo(pos.x, pos.y);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#e6edf3'; // Light ink for dark mode
    ctx.lineWidth = brushSize.value;
}

function draw(e) {
    e.preventDefault();
    if (!isDrawing) return;
    
    const pos = getPos(e);
    currentStroke.push(pos);
    
    ctx.lineTo(pos.x, pos.y);
    ctx.stroke();
}

function stopDrawing(e) {
    e.preventDefault();
    if (!isDrawing) return;
    isDrawing = false;
    ctx.closePath();
    
    if (currentStroke.length > 1) {
        strokes.push({
            path: currentStroke,
            width: ctx.lineWidth
        });
    }
}

// Event Listeners for Drawing
canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('mouseup', stopDrawing);
canvas.addEventListener('mouseout', stopDrawing);

canvas.addEventListener('touchstart', startDrawing, { passive: false });
canvas.addEventListener('touchmove', draw, { passive: false });
canvas.addEventListener('touchend', stopDrawing, { passive: false });

// Undo feature
undoBtn.addEventListener('click', () => {
    if (strokes.length === 0) return;
    strokes.pop(); // Remove last stroke
    redrawCanvas();
});

// Clear feature
clearBtn.addEventListener('click', () => {
    strokes = [];
    redrawCanvas();
    resetResult();
});

// Ctrl+Z for undo
document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'z') {
        undoBtn.click();
    }
});

function redrawCanvas() {
    initCanvas();
    strokes.forEach(stroke => {
        ctx.beginPath();
        const pos = stroke.path[0];
        ctx.moveTo(pos.x, pos.y);
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.strokeStyle = '#e6edf3';
        ctx.lineWidth = stroke.width;
        
        for (let i = 1; i < stroke.path.length; i++) {
            ctx.lineTo(stroke.path[i].x, stroke.path[i].y);
        }
        ctx.stroke();
    });
}

// Result UI Handling
function resetResult() {
    resultPlaceholder.classList.remove('hidden');
    resultContent.classList.add('hidden');
    loadingIndicator.classList.add('hidden');
    errorMsg.classList.add('hidden');
}

function showLoading() {
    resultPlaceholder.classList.add('hidden');
    resultContent.classList.add('hidden');
    errorMsg.classList.add('hidden');
    loadingIndicator.classList.remove('hidden');
    solveBtn.disabled = true;
    solveBtn.style.opacity = 0.6;
}

function showError(msg) {
    loadingIndicator.classList.add('hidden');
    errorMsg.classList.remove('hidden');
    errorMsg.textContent = msg;
    solveBtn.disabled = false;
    solveBtn.style.opacity = 1;
}

function showResult(expression, result) {
    loadingIndicator.classList.add('hidden');
    resultContent.classList.remove('hidden');
    
    expressionOutput.textContent = expression;
    resultOutput.textContent = result;
    
    solveBtn.disabled = false;
    solveBtn.style.opacity = 1;
}

// Generate ML-compatible image (White background, Black strokes)
function generateMLImage() {
    const hiddenCanvas = document.createElement('canvas');
    hiddenCanvas.width = canvas.width;
    hiddenCanvas.height = canvas.height;
    const hCtx = hiddenCanvas.getContext('2d');
    
    // Fill white background
    hCtx.fillStyle = '#FFFFFF';
    hCtx.fillRect(0, 0, hiddenCanvas.width, hiddenCanvas.height);
    
    // Draw strokes in black
    strokes.forEach(stroke => {
        hCtx.beginPath();
        const pos = stroke.path[0];
        hCtx.moveTo(pos.x, pos.y);
        hCtx.lineCap = 'round';
        hCtx.lineJoin = 'round';
        hCtx.strokeStyle = '#000000';
        hCtx.lineWidth = stroke.width;
        
        for (let i = 1; i < stroke.path.length; i++) {
            hCtx.lineTo(stroke.path[i].x, stroke.path[i].y);
        }
        hCtx.stroke();
    });
    
    return hiddenCanvas.toDataURL('image/png');
}

// Solve API Call
solveBtn.addEventListener('click', async () => {
    if (strokes.length === 0) {
        showError("Please draw an equation first!");
        return;
    }
    
    showLoading();
    
    const base64Image = generateMLImage();
    
    try {
        const response = await fetch('/api/solve', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image_base64: base64Image })
        });
        
        const data = await response.json();
        
        if (response.ok && !data.error) {
            showResult(data.expression, data.result);
        } else {
            showError(data.error || data.detail || "Failed to solve equation.");
        }
    } catch (err) {
        showError("Network error. Is the server running?");
    }
});
