document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("prediction-form");
    const promptInput = document.getElementById("prompt-text");
    const modelSelector = document.getElementById("model-selector");
    
    const predictionDisplay = document.getElementById("prediction-display");
    const candidatesContainer = document.getElementById("candidates-container");
    const latencyDisplay = document.getElementById("latency-display");
    const insightsDisplay = document.getElementById("insights-display");

    form.addEventListener("submit", async (e) => {
        e.preventDefault();

        const promptValue = promptInput.value.trim();
        const modelValue = modelSelector.value;

        if (!promptValue) {
            alert("Please input prompt context.");
            return;
        }

        // Show loading state
        predictionDisplay.innerHTML = `<span class="placeholder-text">[COMPUTING...]</span>`;
        candidatesContainer.innerHTML = `<div class="no-data">// Resolving probabilities...</div>`;
        latencyDisplay.innerHTML = `--<span class="ms-unit">ms</span>`;
        insightsDisplay.innerHTML = `<p class="placeholder-text">// Dynamic AI parsing logs...</p>`;

        try {
            const startTime = performance.now();
            
            const response = await fetch("/predict", {
                method: "POST",
                headers: {
                    "Content-Type": "application/x-www-form-urlencoded"
                },
                body: new URLSearchParams({
                    prompt: promptValue,
                    model_type: modelValue
                })
            });

            if (!response.ok) {
                throw new Error("Causal prediction forward-pass failed.");
            }

            const data = await response.json();
            const endTime = performance.now();
            
            // Format dynamic inference latency
            const duration = Math.round(endTime - startTime);

            if (data.error) {
                predictionDisplay.innerHTML = `<span class="placeholder-text" style="color: var(--neon-magenta)">[ERROR: FAILED]</span>`;
                insightsDisplay.innerHTML = `<p style="color: var(--neon-magenta)">${data.error}</p>`;
                return;
            }

            // 1. Render primary next word prediction
            const predictions = data.predictions;
            if (predictions && predictions.length > 0) {
                const primaryPrediction = predictions[0];
                predictionDisplay.innerHTML = `<span class="glitch" data-text="${primaryPrediction.word.toUpperCase()}">${primaryPrediction.word.toUpperCase()}</span>`;
                
                // 2. Render distribution progress bars
                candidatesContainer.innerHTML = "";
                predictions.forEach(pred => {
                    const pct = (pred.confidence * 100).toFixed(1);
                    const row = document.createElement("div");
                    row.className = "candidate-row";
                    row.innerHTML = `
                        <div class="candidate-info">
                            <span class="candidate-word">${pred.word}</span>
                            <span class="candidate-pct">${pct}%</span>
                        </div>
                        <div class="candidate-progress">
                            <div class="cand-bar" style="width: 0%; transition: width 0.6s cubic-bezier(0.1, 0.8, 0.3, 1);"></div>
                        </div>
                    `;
                    candidatesContainer.appendChild(row);
                    
                    // Trigger animation frame to grow the bar smoothly
                    requestAnimationFrame(() => {
                        row.querySelector(".cand-bar").style.width = `${pct}%`;
                    });
                });
            } else {
                predictionDisplay.innerHTML = `<span class="placeholder-text">[NONE]</span>`;
            }

            // 3. Render Latency
            latencyDisplay.innerHTML = `${data.inference_time ? Math.round(data.inference_time * 1000) : duration}<span class="ms-unit">ms</span>`;

            // 4. Render Causal AI Insights
            insightsDisplay.innerHTML = `<p>${data.ai_insights}</p>`;

        } catch (error) {
            console.error(error);
            predictionDisplay.innerHTML = `<span class="placeholder-text" style="color: var(--neon-magenta)">[SYSTEM CORRUPT]</span>`;
            insightsDisplay.innerHTML = `<p style="color: var(--neon-magenta)">Forward pass timed out or WSL core crashed. Ensure pipeline has trained models.</p>`;
        }
    });
});
