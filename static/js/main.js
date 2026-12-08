/**
 * AI Travel Agent - Main Client Scripts
 */

document.addEventListener("DOMContentLoaded", () => {
  // 1. Dark / Light Theme Toggle
  const themeToggle = document.getElementById("themeToggle");
  const html = document.documentElement;

  const savedTheme = localStorage.getItem("travel_theme") || "dark";
  html.setAttribute("data-theme", savedTheme);

  if (themeToggle) {
    updateThemeButtonText(savedTheme);

    themeToggle.addEventListener("click", () => {
      const current = html.getAttribute("data-theme") || "dark";
      const next = current === "dark" ? "light" : "dark";
      html.setAttribute("data-theme", next);
      localStorage.setItem("travel_theme", next);
      updateThemeButtonText(next);
    });
  }

  function updateThemeButtonText(theme) {
    if (!themeToggle) return;
    themeToggle.innerHTML = theme === "dark" ? "☀️ Light" : "🌙 Dark";
  }

  // 2. Real-time uppercase input enforcement on typed inputs
  document.querySelectorAll(".uppercase-input").forEach((input) => {
    input.addEventListener("input", (e) => {
      const start = input.selectionStart;
      const end = input.selectionEnd;
      input.value = input.value.toUpperCase();
      input.setSelectionRange(start, end);
    });
  });

  // 3. Alert auto-dismiss
  document.querySelectorAll(".alert-dismissible").forEach((alert) => {
    setTimeout(() => {
      alert.style.opacity = "0";
      setTimeout(() => alert.remove(), 300);
    }, 5000);
  });
});
