(function () {
  var dataEl = document.getElementById('classChartData');
  var canvas = document.getElementById('classChart');
  var reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  if (dataEl && canvas && typeof Chart !== 'undefined') {
    var labels = JSON.parse(dataEl.dataset.labels || '[]');
    var values = JSON.parse(dataEl.dataset.values || '[]');

    new Chart(canvas, {
      type: 'doughnut',
      data: {
        labels: labels,
        datasets: [{
          data: values,
          backgroundColor: ['#6366f1', '#10b981', '#ef4444'],
          borderWidth: 0
        }]
      },
      options: {
        cutout: '65%',
        animation: reducedMotion ? false : {
          animateRotate: true,
          animateScale: true,
          duration: 1500,
          easing: 'easeOutQuart'
        },
        plugins: {
          legend: {
            position: 'bottom',
            labels: { boxWidth: 12, font: { size: 12 } }
          }
        }
      }
    });
  }

  var nucleotideData = document.getElementById('nucleotideChartData');
  var nucleotideCanvas = document.getElementById('nucleotideChart');
  if (nucleotideData && nucleotideCanvas && typeof Chart !== 'undefined') {
    new Chart(nucleotideCanvas, {
      type: 'bar',
      data: {
        labels: JSON.parse(nucleotideData.dataset.labels || '[]'),
        datasets: [{
          label: 'Jumlah karakter',
          data: JSON.parse(nucleotideData.dataset.values || '[]'),
          backgroundColor: '#39bda7',
          borderRadius: 5
        }]
      },
      options: {
        indexAxis: 'y',
        animation: reducedMotion ? false : { duration: 900 },
        plugins: { legend: { display: false } },
        scales: { x: { beginAtZero: true, ticks: { precision: 0 } } }
      }
    });
  }

  var splitData = document.getElementById('splitChartData');
  var splitCanvas = document.getElementById('splitChart');
  if (splitData && splitCanvas && typeof Chart !== 'undefined') {
    new Chart(splitCanvas, {
      type: 'bar',
      data: {
        labels: JSON.parse(splitData.dataset.labels || '[]'),
        datasets: [
          {
            label: 'Training',
            data: JSON.parse(splitData.dataset.train || '[]'),
            backgroundColor: '#39bda7',
            borderRadius: 5
          },
          {
            label: 'Testing',
            data: JSON.parse(splitData.dataset.test || '[]'),
            backgroundColor: '#7898ed',
            borderRadius: 5
          }
        ]
      },
      options: {
        animation: reducedMotion ? false : { duration: 900 },
        plugins: { legend: { position: 'bottom' } },
        scales: { y: { beginAtZero: true, ticks: { precision: 0 } } }
      }
    });
  }

  if (reducedMotion) return;

  document.querySelectorAll('.stat-value').forEach(function (el) {
    var textNode = Array.prototype.find.call(el.childNodes, function (node) {
      return node.nodeType === Node.TEXT_NODE && node.nodeValue.trim();
    });
    if (!textNode) return;

    var original = textNode.nodeValue;
    var match = original.match(/^(\s*)(-?[\d,]+(?:\.\d+)?)(.*)$/);
    if (!match) return;

    var target = Number(match[2].replace(/,/g, ''));
    if (!Number.isFinite(target)) return;
    var decimals = (match[2].split('.')[1] || '').length;
    var duration = 1200;
    var start = performance.now();

    function step(now) {
      var p = Math.min((now - start) / duration, 1);
      var eased = 1 - Math.pow(1 - p, 3);
      var current = (target * eased).toFixed(decimals);
      textNode.nodeValue = match[1] + current + match[3];
      if (p < 1) requestAnimationFrame(step);
    }

    requestAnimationFrame(step);
  });
})();