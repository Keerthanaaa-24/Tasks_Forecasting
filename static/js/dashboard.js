/* Smart City Prediction & Forecasting System — Shared JS Utilities */

// Chart.js dark theme defaults
if (window.Chart) {
  Chart.defaults.color = '#94a3b8';
  Chart.defaults.borderColor = 'rgba(110, 168, 254, 0.12)';
  Chart.defaults.font.family = "'Inter', 'Segoe UI', system-ui, sans-serif";
}

function showToast(message, type = 'info') {
  let container = document.getElementById('toastContainer');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toastContainer';
    container.className = 'toast-container-custom';
    document.body.appendChild(container);
  }
  const toast = document.createElement('div');
  toast.className = `toast-item ${type}`;
  const icon = type === 'error' ? 'fa-circle-exclamation text-danger' :
               type === 'success' ? 'fa-circle-check text-success' :
               'fa-circle-info text-info';
  toast.innerHTML = `<i class="fa-solid ${icon}"></i><span>${escapeHtml(message)}</span>`;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transition = 'opacity 0.3s ease';
    setTimeout(() => toast.remove(), 300);
  }, 4200);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// Responsive sidebar toggle
document.addEventListener('DOMContentLoaded', () => {
  const sidebar = document.getElementById('appSidebar');
  const toggleBtn = document.getElementById('sidebarToggle');
  const backdrop = document.getElementById('sidebarBackdrop');

  if (toggleBtn && sidebar && backdrop) {
    toggleBtn.addEventListener('click', () => {
      sidebar.classList.toggle('open');
      backdrop.classList.toggle('show');
    });
    backdrop.addEventListener('click', () => {
      sidebar.classList.remove('open');
      backdrop.classList.remove('show');
    });
  }
});

// Active chart registry per canvas id so updates destroy cleanly
const _chartInstances = {};

function renderLineForecastChart(canvasId, labels, histValues, predLabel, predValue, unit, color = '#22d3ee') {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !window.Chart) return;
  if (_chartInstances[canvasId]) {
    _chartInstances[canvasId].destroy();
  }

  const allLabels = predLabel ? [...labels, predLabel] : [...labels];
  const histSeries = predLabel ? [...histValues, null] : [...histValues];
  const predSeries = predLabel
    ? [...new Array(Math.max(0, histValues.length - 1)).fill(null), histValues[histValues.length - 1] ?? null, predValue]
    : [];

  const datasets = [
    {
      label: `Historical (${unit})`,
      data: histSeries,
      borderColor: color,
      backgroundColor: hexToRgba(color, 0.14),
      fill: true,
      tension: 0.35,
      borderWidth: 2.2,
      pointRadius: 2.5,
      pointHoverRadius: 5,
    },
  ];

  if (predLabel !== null && predLabel !== undefined && predValue !== null && predValue !== undefined) {
    datasets.push({
      label: `Predicted (${unit})`,
      data: predSeries,
      borderColor: '#a78bfa',
      backgroundColor: '#a78bfa',
      borderDash: [6, 5],
      borderWidth: 2.6,
      pointRadius: [
        ...new Array(histValues.length).fill(0),
        7,
      ],
      pointHoverRadius: 8,
      pointBackgroundColor: '#22d3ee',
      pointBorderColor: '#fff',
      pointBorderWidth: 2,
    });
  }

  _chartInstances[canvasId] = new Chart(canvas.getContext('2d'), {
    type: 'line',
    data: { labels: allLabels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { labels: { usePointStyle: true, boxWidth: 8 } },
        tooltip: {
          backgroundColor: 'rgba(11, 20, 40, 0.94)',
          borderColor: 'rgba(34, 211, 238, 0.35)',
          borderWidth: 1,
        },
      },
      scales: {
        x: { grid: { display: false }, ticks: { maxTicksLimit: 8 } },
        y: { grid: { color: 'rgba(110, 168, 254, 0.08)' } },
      },
    },
  });
}

function renderBarComparisonChart(canvasId, labels, seriesA, labelA, seriesB, labelB, unit) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !window.Chart) return;
  if (_chartInstances[canvasId]) {
    _chartInstances[canvasId].destroy();
  }
  const datasets = [
    {
      label: `${labelA} (${unit})`,
      data: seriesA,
      backgroundColor: 'rgba(34, 211, 238, 0.72)',
      borderColor: '#22d3ee',
      borderWidth: 1,
      borderRadius: 8,
    },
  ];
  if (seriesB && seriesB.length) {
    datasets.push({
      label: `${labelB} (${unit})`,
      data: seriesB,
      backgroundColor: 'rgba(139, 92, 246, 0.65)',
      borderColor: '#a78bfa',
      borderWidth: 1,
      borderRadius: 8,
    });
  }
  _chartInstances[canvasId] = new Chart(canvas.getContext('2d'), {
    type: 'bar',
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { usePointStyle: true, boxWidth: 8 } },
        tooltip: {
          backgroundColor: 'rgba(11, 20, 40, 0.94)',
          borderColor: 'rgba(34, 211, 238, 0.35)',
          borderWidth: 1,
        },
      },
      scales: {
        x: { grid: { display: false } },
        y: { grid: { color: 'rgba(110, 168, 254, 0.08)' }, beginAtZero: true },
      },
    },
  });
}

function renderMiniSparkline(canvasId, labels, values, color = '#22d3ee') {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !window.Chart) return;
  if (_chartInstances[canvasId]) {
    _chartInstances[canvasId].destroy();
  }
  _chartInstances[canvasId] = new Chart(canvas.getContext('2d'), {
    type: 'line',
    data: {
      labels,
      datasets: [{
        data: values,
        borderColor: color,
        backgroundColor: hexToRgba(color, 0.16),
        fill: true,
        tension: 0.4,
        borderWidth: 2,
        pointRadius: 0,
        pointHoverRadius: 4,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { display: false },
        y: { grid: { color: 'rgba(110, 168, 254, 0.06)' }, ticks: { maxTicksLimit: 4 } },
      },
    },
  });
}

function hexToRgba(hex, alpha) {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return `rgba(34, 211, 238, ${alpha})`;
  const r = parseInt(clean.substring(0, 2), 16);
  const g = parseInt(clean.substring(2, 4), 16);
  const b = parseInt(clean.substring(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

// Generic module form binder
function bindForecastForm(options) {
  const form = document.getElementById(options.formId || 'predictForm');
  if (!form) return;
  const submitBtn = form.querySelector('button[type="submit"]');
  const originalBtnHtml = submitBtn ? submitBtn.innerHTML : 'Predict';
  const errorBox = document.getElementById('formError');

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (errorBox) {
      errorBox.classList.add('d-none');
      errorBox.textContent = '';
    }
    const formData = new FormData(form);
    const payload = {};
    for (const [k, v] of formData.entries()) {
      payload[k] = v;
    }

    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.innerHTML = '<span class="spinner-sm"></span> Running Forecast...';
    }

    try {
      const resp = await fetch(`/api/predict/${options.moduleId}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || 'Prediction request failed.');
      }

      if (typeof options.onSuccess === 'function') {
        options.onSuccess(data);
      }

      const downloadBtn = document.getElementById('downloadCsvBtn');
      if (downloadBtn && data.prediction && data.prediction.id) {
        downloadBtn.href = `/api/history/${data.prediction.id}/download`;
        downloadBtn.classList.remove('d-none');
      }

      const tsEl = document.getElementById('resultTimestamp');
      if (tsEl && data.prediction) {
        tsEl.textContent = data.prediction.created_at;
      }

      const resultSection = document.getElementById('resultPanel');
      if (resultSection) {
        resultSection.classList.remove('d-none');
      }

      showToast('Forecast generated and saved to history.', 'success');
    } catch (err) {
      if (errorBox) {
        errorBox.textContent = err.message;
        errorBox.classList.remove('d-none');
      }
      showToast(err.message, 'error');
    } finally {
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.innerHTML = originalBtnHtml;
      }
    }
  });
}

