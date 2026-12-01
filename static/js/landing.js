(function () {
  var dataElement = document.getElementById('datasetData');
  var body = document.getElementById('datasetBody');

  if (dataElement && body) {
    var records = JSON.parse(dataElement.textContent || '[]');
    var search = document.getElementById('datasetSearch');
    var classFilter = document.getElementById('datasetClass');
    var splitFilter = document.getElementById('datasetSplit');
    var count = document.getElementById('datasetCount');
    var pageInfo = document.getElementById('datasetPageInfo');
    var previous = document.getElementById('datasetPrev');
    var next = document.getElementById('datasetNext');
    var pageSize = 25;
    var currentPage = 1;
    var filtered = records;

    function renderTable() {
      var query = search.value.trim().toUpperCase();
      var selectedClass = classFilter.value;
      var selectedSplit = splitFilter.value;
      filtered = records.filter(function (record) {
        return (!query || record.sequence.indexOf(query) !== -1) &&
          (!selectedClass || record.class === selectedClass) &&
          (!selectedSplit || record.split === selectedSplit);
      });

      var pageCount = Math.max(1, Math.ceil(filtered.length / pageSize));
      currentPage = Math.min(currentPage, pageCount);
      var start = (currentPage - 1) * pageSize;
      var visible = filtered.slice(start, start + pageSize);
      body.replaceChildren();

      if (!visible.length) {
        var emptyRow = document.createElement('tr');
        var emptyCell = document.createElement('td');
        emptyCell.colSpan = 5;
        emptyCell.className = 'text-muted text-center py-4';
        emptyCell.textContent = 'Tidak ada sekuens yang cocok dengan filter.';
        emptyRow.appendChild(emptyCell);
        body.appendChild(emptyRow);
      } else {
        visible.forEach(function (record) {
          var row = document.createElement('tr');
          var idCell = document.createElement('td');
          var sequenceCell = document.createElement('td');
          var classCell = document.createElement('td');
          var splitCell = document.createElement('td');
          var ambiguousCell = document.createElement('td');
          var badge = document.createElement('span');

          idCell.className = 'seq-mono';
          idCell.textContent = record.id;
          sequenceCell.className = 'seq-mono';
          sequenceCell.textContent = record.sequence;
          badge.className = 'badge-class badge-' + record.class;
          badge.textContent = record.class;
          classCell.appendChild(badge);
          splitCell.textContent = record.split;
          splitCell.className = record.split === 'train' ? 'text-success' :
            (record.split === 'test' ? 'text-primary' : 'text-muted');
          ambiguousCell.textContent = record.ambiguous ? 'Ya' : 'Tidak';
          row.append(idCell, sequenceCell, classCell, splitCell, ambiguousCell);
          body.appendChild(row);
        });
      }

      count.textContent = filtered.length.toLocaleString('id-ID') + ' sampel';
      pageInfo.textContent = filtered.length
        ? 'Menampilkan ' + (start + 1) + '–' + Math.min(start + pageSize, filtered.length) +
          ' dari ' + filtered.length.toLocaleString('id-ID')
        : 'Tidak ada hasil';
      previous.disabled = currentPage <= 1;
      next.disabled = currentPage >= pageCount;
    }

    search.addEventListener('input', function () {
      currentPage = 1;
      renderTable();
    });
    classFilter.addEventListener('change', function () {
      currentPage = 1;
      renderTable();
    });
    splitFilter.addEventListener('change', function () {
      currentPage = 1;
      renderTable();
    });
    previous.addEventListener('click', function () {
      currentPage = Math.max(1, currentPage - 1);
      renderTable();
    });
    next.addEventListener('click', function () {
      currentPage += 1;
      renderTable();
    });

    renderTable();
  }

  function initializePagedRows(dataId, bodyId, previousId, nextId, infoId, columns) {
    var source = document.getElementById(dataId);
    var target = document.getElementById(bodyId);
    var previousButton = document.getElementById(previousId);
    var nextButton = document.getElementById(nextId);
    var info = document.getElementById(infoId);
    if (!source || !target || !previousButton || !nextButton || !info) return;

    var items = JSON.parse(source.textContent || '[]');
    var page = 1;
    var size = 25;

    function render() {
      var pages = Math.max(1, Math.ceil(items.length / size));
      page = Math.min(page, pages);
      var start = (page - 1) * size;
      target.replaceChildren();
      items.slice(start, start + size).forEach(function (item) {
        var row = document.createElement('tr');
        columns.forEach(function (column) {
          var cell = document.createElement('td');
          var value = column.value(item);
          cell.textContent = value == null ? '' : String(value);
          if (column.className) cell.className = column.className;
          if (column.classFor) cell.className = column.classFor(item);
          row.appendChild(cell);
        });
        target.appendChild(row);
      });
      info.textContent = items.length
        ? 'Menampilkan ' + (start + 1) + '–' + Math.min(start + size, items.length) +
          ' dari ' + items.length.toLocaleString('id-ID')
        : 'Tidak ada data';
      previousButton.disabled = page <= 1;
      nextButton.disabled = page >= pages;
    }
    previousButton.addEventListener('click', function () { page = Math.max(1, page - 1); render(); });
    nextButton.addEventListener('click', function () { page += 1; render(); });
    render();
  }

  initializePagedRows(
    'testPredictionsData', 'testPredictionsBody',
    'testPredictionsPrev', 'testPredictionsNext', 'testPredictionsPageInfo',
    [
      { value: function (row) { return row.id; }, className: 'seq-mono' },
      { value: function (row) { return row.actual; } },
      { value: function (row) { return row.predicted; } },
      { value: function (row) { return row.correct ? 'Benar' : 'Salah'; },
        classFor: function (row) { return row.correct ? 'text-success fw-bold' : 'text-danger fw-bold'; } },
      { value: function (row) { return (row.confidence * 100).toFixed(2) + '%'; } },
      { value: function (row) {
        return ['EI', 'IE', 'N'].map(function (label) {
          return label + ' ' + ((row.probabilities[label] || 0) * 100).toFixed(1) + '%';
        }).join(' · ');
      }, className: 'seq-mono small' }
    ]
  );
  initializePagedRows(
    'ambiguousSamplesData', 'ambiguousSamplesBody',
    'ambiguousSamplesPrev', 'ambiguousSamplesNext', 'ambiguousSamplesPageInfo',
    [
      { value: function (row) { return row.id; }, className: 'seq-mono' },
      { value: function (row) { return row.class; } },
      { value: function (row) { return row.split; } },
      { value: function (row) {
        return row.positions.map(function (item) {
          return item.symbol + '@' + item.position;
        }).join(', ');
      }, className: 'seq-mono small' },
      { value: function (row) { return row.sequence; }, className: 'seq-mono small' }
    ]
  );

  var benchmarkData = document.getElementById('benchmarkData');
  var benchmarkCanvas = document.getElementById('benchmarkChart');
  var runtimeCanvas = document.getElementById('runtimeChart');
  if (benchmarkData && benchmarkCanvas && typeof Chart !== 'undefined') {
    var candidates = JSON.parse(benchmarkData.dataset.candidates || '[]');
    var benchmarkLabels = candidates.map(function (candidate) { return candidate.name; });
    var reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    new Chart(benchmarkCanvas, {
      type: 'bar',
      data: {
        labels: benchmarkLabels,
        datasets: [
          {
            label: 'Macro F1 CV (mean)',
            data: candidates.map(function (candidate) { return candidate.f1_macro_mean; }),
            backgroundColor: '#35bda6',
            borderRadius: 5
          },
          {
            label: 'Macro F1 CV (std dev)',
            data: candidates.map(function (candidate) { return candidate.f1_macro_std; }),
            backgroundColor: '#8298df',
            borderRadius: 5
          }
        ]
      },
      options: {
        animation: reducedMotion ? false : { duration: 900 },
        plugins: { legend: { position: 'bottom' } },
        scales: { y: { beginAtZero: true, max: 1 } }
      }
    });
    if (runtimeCanvas) {
      new Chart(runtimeCanvas, {
        type: 'bar',
        data: {
          labels: benchmarkLabels,
          datasets: [{
            label: 'Runtime CV (s)',
            data: candidates.map(function (candidate) { return candidate.cv_runtime_s; }),
            backgroundColor: '#a18ce8',
            borderRadius: 5
          }]
        },
        options: {
          indexAxis: 'y',
          animation: reducedMotion ? false : { duration: 900 },
          plugins: { legend: { display: false } },
          scales: { x: { beginAtZero: true } }
        }
      });
    }
  }

  if ('IntersectionObserver' in window) {
    var sections = document.querySelectorAll('.content-section[id]');
    var navLinks = document.querySelectorAll('.landing-nav a');
    var sectionObserver = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        navLinks.forEach(function (link) {
          link.classList.toggle('nav-current', link.hash === '#' + entry.target.id);
        });
      });
    }, { rootMargin: '-25% 0px -65% 0px' });
    sections.forEach(function (section) { sectionObserver.observe(section); });
  }
})();
