(function () {
  var reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function initializeIcons() {
    if (window.lucide) window.lucide.createIcons();
  }

  function toggleSidebar() {
    var sidebar = document.getElementById('appSidebar');
    var backdrop = document.getElementById('sidebarBackdrop');
    var menu = document.getElementById('mobileMenuBtn');
    if (!sidebar || !backdrop) return;

    var open = sidebar.classList.toggle('show');
    backdrop.classList.toggle('show', open);
    document.body.classList.toggle('nav-open', open);
    if (menu) menu.setAttribute('aria-expanded', String(open));
  }

  function updateWibClock() {
    var clock = document.getElementById('wibClock');
    if (!clock) return;
    var now = new Date();
    clock.textContent = new Intl.DateTimeFormat('en-GB', {
      timeZone: 'Asia/Jakarta',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: false
    }).format(now);
    clock.setAttribute('datetime', now.toISOString());
  }

  function revealInterface() {
    var targets = document.querySelectorAll(
      '.research-hero, .card-mod, .stat-card, .pipeline-list, ' +
      '.content-section > .section-heading, .feature-card, .hero-copy, .helix-stage'
    );
    targets.forEach(function (target, index) {
      if (reducedMotion) {
        target.classList.add('lab-visible');
        return;
      }
      target.classList.add('lab-reveal');
    });

    if (reducedMotion || !('IntersectionObserver' in window)) {
      targets.forEach(function (target) { target.classList.add('lab-visible'); });
      return;
    }

    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        entry.target.classList.add('lab-visible');
        observer.unobserve(entry.target);
      });
    }, { threshold: 0.12, rootMargin: '0px 0px -35px 0px' });

    targets.forEach(function (target, index) {
      target.style.transitionDelay = Math.min(index % 5 * 55, 220) + 'ms';
      observer.observe(target);
    });
  }

  document.addEventListener('DOMContentLoaded', function () {
    initializeIcons();
    revealInterface();
    updateWibClock();
    window.setInterval(updateWibClock, 1000);

    var menu = document.getElementById('mobileMenuBtn');
    var backdrop = document.getElementById('sidebarBackdrop');
    if (menu) menu.addEventListener('click', toggleSidebar);
    if (backdrop) backdrop.addEventListener('click', toggleSidebar);
  });
})();
