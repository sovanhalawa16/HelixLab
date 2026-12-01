(function () {
  var dataEl = document.getElementById('cmChartData');
  var canvas = document.getElementById('cmChart');
  if (!dataEl || !canvas || typeof Chart === 'undefined') return;

  var cm = JSON.parse(dataEl.dataset.cm || '[]');
  var labels = JSON.parse(dataEl.dataset.labels || '[]');
  var reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  new Chart(canvas, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [
        { label: 'Prediksi EI', data: [cm[0][0], cm[1][0], cm[2][0]], backgroundColor: '#6366f1' },
        { label: 'Prediksi IE', data: [cm[0][1], cm[1][1], cm[2][1]], backgroundColor: '#10b981' },
        { label: 'Prediksi N',  data: [cm[0][2], cm[1][2], cm[2][2]], backgroundColor: '#ef4444' }
      ]
    },
    options: {
      animation: reducedMotion ? false : { duration: 1200, easing: 'easeOutQuart' },
      scales: { y: { beginAtZero: true, ticks: { precision: 0 } } },
      plugins: { legend: { position: 'bottom' } }
    }
  });
})();