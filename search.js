const search = document.querySelector('#find-paper');
const groups = Array.from(document.querySelectorAll('[data-group]'));
const shown = document.querySelector('#shown');

document.querySelector('#paper-search').hidden = false;
search.addEventListener('input', () => {
  const query = search.value.trim().toLocaleLowerCase();
  let shownCount = 0;
  for (const group of groups) {
    const papers = Array.from(group.querySelectorAll('[data-paper]'));
    for (const paper of papers) {
      const title = paper.querySelector('.paper-title').textContent.toLocaleLowerCase();
      paper.hidden = !title.includes(query);
      shownCount += Number(!paper.hidden);
    }
    group.hidden = papers.every(paper => paper.hidden);
  }
  shown.textContent = query ? `${shownCount} matching ${shownCount === 1 ? 'manuscript' : 'manuscripts'}` : '';
});
