// The examples: shows one kind of finding, or all of them.
'use strict';

const chips = [...document.querySelectorAll('.chip')];
chips.forEach((chip) => chip.addEventListener('click', () => {
  chips.forEach((c) => c.setAttribute('aria-pressed', c === chip));
  document.querySelectorAll('#board > li').forEach((li) => { li.hidden = !!chip.dataset.kind && li.dataset.kind !== chip.dataset.kind; });
}));
