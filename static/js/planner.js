/**
 * AI Travel Agent - Trip Planner & AJAX Handlers
 */

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("tripPlannerForm");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const loadingStep = document.getElementById("loadingStep");

  // Step messages shown sequentially during generation
  const steps = [
    "Optimizing route & checking itinerary cache...",
    "Querying AI travel architect & local places...",
    "Building dining, shopping & daily schedules...",
    "Computing multi-currency budget & route map...",
  ];

  if (form && loadingOverlay) {
    form.addEventListener("submit", async (e) => {
      const destVal = document.getElementById("destination")?.value?.trim();
      if (!destVal) return; // let server/HTML5 validation handle empty destination

      e.preventDefault();
      loadingOverlay.style.display = "flex";
      let stepIndex = 0;

      const interval = setInterval(() => {
        stepIndex++;
        if (stepIndex < steps.length && loadingStep) {
          loadingStep.textContent = steps[stepIndex];
        } else {
          clearInterval(interval);
        }
      }, 3000);

      try {
        const csrfToken = document.querySelector('input[name="csrf_token"]')?.value
          || document.querySelector('meta[name="csrf-token"]')?.getAttribute("content");
        const payload = {
          origin: document.getElementById("origin")?.value || "",
          destination: destVal,
          stops: document.getElementById("stops")?.value || "",
          duration: document.getElementById("duration")?.value || 3,
          start_date: document.getElementById("start_date")?.value || "",
          travelers: document.getElementById("travelers")?.value || 2,
          currency: document.getElementById("currency")?.value || "INR",
          budget_tier: document.getElementById("budget_tier")?.value || "MODERATE",
          travel_style: document.getElementById("travel_style")?.value || "BALANCED",
          transport_mode: document.getElementById("transport_mode")?.value || "DRIVING",
          model_provider: document.getElementById("model_provider")?.value || "gemini",
          custom_interests: document.getElementById("custom_interests")?.value || "",
        };

        const res = await fetch("/api/generate-plan", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRFToken": csrfToken || "",
          },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        clearInterval(interval);

        if (data.success && data.redirect_url) {
          window.location.href = data.redirect_url;
          return;
        }
        loadingOverlay.style.display = "none";
        alert(data.error || "Could not generate itinerary. Please try again.");
      } catch (err) {
        clearInterval(interval);
        loadingOverlay.style.display = "none";
        form.submit();
      }
    });
  }

  // Quick Destination Preset Chips
  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const dest = chip.getAttribute("data-dest");
      const origin = chip.getAttribute("data-origin") || "";
      const days = chip.getAttribute("data-days") || "3";

      const destInput = document.getElementById("destination");
      const originInput = document.getElementById("origin");
      const durationInput = document.getElementById("duration");

      if (destInput && dest) destInput.value = dest.toUpperCase();
      if (originInput && origin) originInput.value = origin.toUpperCase();
      if (durationInput && days) durationInput.value = days;

      destInput?.focus();
    });
  });

  // Fast Driving Distance Calculator
  const calcDistBtn = document.getElementById("calcDistBtn");
  if (calcDistBtn) {
    calcDistBtn.addEventListener("click", async () => {
      const cityA = document.getElementById("distCityA")?.value;
      const cityB = document.getElementById("distCityB")?.value;
      const resultBox = document.getElementById("distResult");

      if (!cityA || !cityB) {
        if (resultBox) resultBox.textContent = "Please enter both cities.";
        return;
      }

      if (resultBox) resultBox.textContent = "Calculating distance...";

      try {
        const csrfToken = document.querySelector('input[name="csrf_token"]')?.value;
        const res = await fetch("/api/lookup-distance", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRFToken": csrfToken || "",
          },
          body: JSON.stringify({ city_a: cityA, city_b: cityB }),
        });

        const data = await res.json();
        if (data.success && resultBox) {
          resultBox.innerHTML = `<strong>🚗 ${data.city_a} ↔ ${data.city_b}:</strong> ${data.result}`;
        } else if (resultBox) {
          resultBox.textContent = data.error || "Lookup failed.";
        }
      } catch (err) {
        if (resultBox) resultBox.textContent = "Error calculating distance.";
      }
    });
  }
});
