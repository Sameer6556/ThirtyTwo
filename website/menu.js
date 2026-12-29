// The menu button on small screens.
'use strict';
document.documentElement.classList.add('js');

document.addEventListener('DOMContentLoaded', () => {
  const button = document.querySelector('.menu');
  const nav = document.getElementById('nav');
  const open = (on) => {
    nav.classList.toggle('open', on);
    button.setAttribute('aria-expanded', on);
    button.textContent = on ? 'Close' : 'Menu';
  };
  button.addEventListener('click', () => open(!nav.classList.contains('open')));
  nav.addEventListener('click', (e) => { if (e.target.closest('a')) open(false); });
});
