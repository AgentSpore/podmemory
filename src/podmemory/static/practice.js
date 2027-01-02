// Local practice and export. Keep the sample outside the analysis and review state.
(() => {
  const samples = {
    ru: {
      title: 'Что возьмём первым?',
      intro: 'Три готовые карточки по короткому конспекту. Загружать ничего не нужно.',
      note: 'В очередь по порядку встали А, Б и В. Первым обслужат того, кто пришёл раньше. Теперь сложим тарелки с теми же буквами в стопку в том же порядке. Верхней окажется последняя. В программировании такая стопка называется стеком.',
      cards: [
        ['Кого обслужат первым в очереди?', 'А. Он пришёл раньше остальных.'],
        ['Какую тарелку снимем первой?', 'В. Её положили последней, поэтому она сверху.'],
        ['Все на месте. В очередь пришёл Г, а на стопку положили тарелку Г. Кто первый в очереди и какая тарелка сверху?', 'В очереди первым остался А. Сверху теперь тарелка Г.']
      ],
      start: 'Проверить себя', view: 'Заглянуть в конспект', reveal: 'Показать ответ',
      next: 'Дальше', again: 'Ещё раз', finish: 'Теперь вставьте абзац из своего конспекта и посмотрите, какие вопросы получатся.',
      use: 'Вставить свой текст', replace: 'Убрать выбранный файл и перейти к вводу текста?', close: 'Закрыть'
    },
    en: {
      title: 'What comes first?',
      intro: 'A short note and three sample cards. No upload needed.',
      note: 'A, B and C join a queue in that order. The first to arrive is served first. Now pile up plates labelled A, B and C in the same order. The last plate goes on top. In programming, this is called a stack.',
      cards: [
        ['Who gets served first in the queue?', 'A. They arrived first.'],
        ['Which plate do you take first?', 'C. It went on last, so it sits on top.'],
        ['Nobody leaves. D joins the queue and plate D goes on the stack. Who is first in line and which plate is on top?', 'A is still first in line. Plate D is now on top.']
      ],
      start: 'Test yourself', view: 'View note', reveal: 'Reveal answer', next: 'Next',
      again: 'Try again', finish: 'Now paste a paragraph from your own notes to see what questions you get.',
      use: 'Use my notes', replace: 'Remove the selected file and switch to text?', close: 'Close'
    }
  };

  /** @param {string} tag @param {string} [text] @param {string} [style] */
  function node(tag, text = '', style = '') {
    const element = document.createElement(tag);
    element.textContent = text;
    element.className = style;
    return element;
  }

  /** @param {string} label @param {() => void} action @param {string} [style] */
  function button(label, action, style = '') {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'action-btn ' + style;
    b.textContent = label;
    b.onclick = e => { if (e.detail < 2 || ('pointerType' in e && e.pointerType === 'touch')) action(); };
    return b;
  }

  /** @param {string} title @param {string} close */
  function modal(title, close) {
    document.querySelectorAll('dialog.practice:not([open])').forEach(el => el.remove());
    const box = document.createElement('dialog');
    box.className = 'practice';
    box.setAttribute('aria-labelledby', 'practiceTitle');
    const heading = node('h2', title);
    heading.id = 'practiceTitle';
    heading.tabIndex = -1;
    const dismiss = button('×', () => box.close(), 'close');
    dismiss.setAttribute('aria-label', close);
    const bar = node('div', '', 'bar');
    bar.append(heading, dismiss);
    box.append(bar);
    box.onclose = () => box.remove();
    document.body.append(box);
    box.showModal();
    heading.focus();
    return {box, heading};
  }

  function sample() {
    const copy = document.documentElement.lang === 'ru' ? samples.ru : samples.en;
    const {box, heading} = modal(copy.title, copy.close);
    const body = node('div');
    const hint = node('details');
    hint.append(node('summary', copy.view), node('p', copy.note));
    box.append(body);
    function useNotes() {
      if (uploadedFile) {
        if (!window.confirm(copy.replace)) return;
        resetSpeechLanguage();
        clearFileSource();
        resetSharing();
      }
      box.close();
      document.getElementById('pastePanel')?.setAttribute('open', '');
      document.getElementById('pasteInput')?.focus();
    }
    function start() {
      heading.textContent = copy.title;
      body.replaceChildren(node('p', copy.intro), node('p', copy.note, 'answer'),
        button(copy.start, () => card(0), 'primary'));
      heading.focus();
    }
    /** @param {number} index */
    function card(index) {
      const [question, answer] = copy.cards[index];
      heading.textContent = (index + 1) + ' / ' + copy.cards.length;
      hint.removeAttribute('open');
      const reveal = button(copy.reveal, () => {
        const response = node('p', answer, 'answer');
        response.tabIndex = -1;
        reveal.replaceWith(response);
        if (index + 1 < copy.cards.length) {
          body.append(button(copy.next, () => card(index + 1), 'primary'));
        } else {
          const actions = node('div', '', 'result-actions');
          actions.append(button(copy.use, useNotes, 'primary'), button(copy.again, start));
          body.append(node('p', copy.finish), actions);
        }
        response.focus();
      }, 'primary');
      const prompt = node('h3', question);
      prompt.tabIndex = -1;
      body.replaceChildren(hint, prompt, reveal);
      prompt.focus();
    }
    start();
  }

  const entry = document.getElementById('sampleStart');
  if (typeof document.createElement('dialog').showModal !== 'function') return;
  if (entry) {
    entry.hidden = false;
    entry.onclick = () => {
      entry.focus({preventScroll:true});
      sample();
    };
  }

  const messages = {
    ru: ['Закрыть', 'Открытые ответы проверяет преподаватель. Образец ответа — в общем отзыве Moodle.', 'Выбрать все', 'Скачать .txt', 'Пропущено пустых или некорректных карточек', 'Ручная проверка', 'Правильный вариант', 'Выбрано'],
    en: ['Close', 'Teachers grade open answers manually. The sample answer appears in general feedback.', 'Select all', 'Download .txt', 'Empty or invalid cards skipped', 'Manual grading', 'Correct option', 'Selected'],
    zh: ['关闭', '选择要导入 Moodle 题库的卡片。开放题由教师评分，参考答案在总体反馈中。', '全选', '下载 .txt', '已跳过空白或无效卡片', '人工评分', '正确选项', '已选']
  };

  /** @typedef {Flashcard & {options?:string[], correctIndex?:number, explanation?:string}} Item */
  /** @param {Item} card @param {HTMLElement} list @param {string} essay @param {string} correct */
  function cardRow(card, list, essay, correct) {
    const row = node('label');
    const check = document.createElement('input');
    check.type = 'checkbox';
    check.checked = true;
    row.append(check, card.q);
    if (card.options && card.correctIndex !== undefined) {
      row.append(node('small', card.options.join(' · ')),
        node('small', correct + ': ' + card.options[card.correctIndex]),
        node('small', card.explanation ?? card.a));
    } else {
      row.append(node('small', essay + ' · ' + card.a));
    }
    list.append(row);
    return check;
  }

  /** @param {Item[]} source */
  function preview(source) {
    const {PodGift} = /** @type {Window & {PodGift?:{validate:(c:unknown)=>boolean,serialize:(cards:Item[])=>string}}} */ (window);
    if (!PodGift) return toast({ru:'Обновите страницу для экспорта в Moodle', en:'Reload to export to Moodle', zh:'请刷新页面后导出到 Moodle'}[currentLang], 'error');
    const [close, intro, all, save, skipped, essay, correct, selected] = messages[currentLang];
    const {box} = modal('Moodle GIFT', close);
    box.append(node('p', intro));
    const cards = source.filter(PodGift.validate);
    if (cards.length < source.length) box.append(node('p', skipped + ': ' + (source.length - cards.length)));
    if (!cards.length) return;
    const list = node('fieldset');
    list.setAttribute('aria-label', 'Moodle GIFT');
    const master = document.createElement('input');
    master.type = 'checkbox';
    const label = node('label');
    label.append(master, all);
    box.append(label, list);
    const controls = cards.map(card => cardRow(card, list, essay, correct));
    const selection = () => cards.filter((_, i) => controls[i].checked);
    const count = node('p');
    count.setAttribute('role', 'status');
    const download = button(save, () => {
      const file = new Blob([PodGift.serialize(selection())], {type:'text/plain;charset=utf-8'});
      const link = document.createElement('a');
      link.href = URL.createObjectURL(file);
      link.download = 'podmemory.gift.txt';
      box.append(link);
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      box.close();
    }, 'primary');
    function update() {
      const size = selection().length;
      count.textContent = selected + ': ' + size + ' / ' + cards.length;
      master.checked = size === cards.length;
      master.indeterminate = size > 0 && !master.checked;
      download.disabled = size === 0;
    }
    master.onchange = () => {
      for (const control of controls) control.checked = master.checked;
      update();
    };
    list.onchange = update;
    const footer = node('div', '', 'gift-footer');
    footer.append(count, download);
    box.append(footer);
    update();
  }

  if (!('PodGift' in window)) return;
  document.documentElement.classList.add('gift-ready');
  document.addEventListener('click', event => {
    if (event.target instanceof Element && event.target.id === 'giftStart' && currentAnalysis?.flashcards) {
      preview(currentAnalysis.flashcards);
    }
  });
})();
