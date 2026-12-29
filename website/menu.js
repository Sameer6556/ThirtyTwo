// The bar at the top of every page.
'use strict';

document.addEventListener('DOMContentLoaded', () => {
  const bar = document.querySelector('.bar');
  const nav = document.getElementById('nav');
  const menu = document.querySelector('.menu');

  // it is clear over the big X-ray of the front page, and white everywhere else
  const paint = () => bar.classList.toggle('solid', scrollY > 40 || nav.classList.contains('open'));
  const open = (on) => { nav.classList.toggle('open', on); menu.setAttribute('aria-expanded', on); paint(); };

  menu.addEventListener('click', () => open(!nav.classList.contains('open')));                    // on small screens
  document.addEventListener('click', (e) => { if (!bar.contains(e.target)) open(false); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && nav.classList.contains('open')) { open(false); menu.focus(); } });
  nav.addEventListener('focusout', (e) => { if (e.relatedTarget && !bar.contains(e.relatedTarget)) open(false); });
  addEventListener('scroll', paint, { passive: true });
  addEventListener('pageshow', () => open(false));                                                // back from another page
});
