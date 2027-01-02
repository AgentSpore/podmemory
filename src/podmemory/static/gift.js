(() => {
  'use strict';

  /** @typedef {{q:string, a:string, options?:string[], correctIndex?:number, explanation?:string}} Card */

  /** @param {unknown} value */
  function populated(value) {
    return typeof value === 'string' && value.trim() !== '' && !value.includes('\0');
  }

  /** @param {unknown} options @param {unknown} key */
  function validChoices(options, key) {
    if (!Array.isArray(options) || options.length < 2) return false;
    if (typeof key !== 'number' || !Number.isInteger(key) || key < 0 || key >= options.length) return false;
    const distinct = new Set();
    for (const option of options) {
      if (!populated(option)) return false;
      distinct.add(option.trim().normalize());
    }
    return distinct.size === options.length;
  }

  /** @param {unknown} card @returns {card is {q:string, a:string}} */
  function completePair(card) {
    if (!card || typeof card !== 'object' || !('q' in card) || !('a' in card)) return false;
    return populated(card.q) && populated(card.a);
  }

  /** @param {unknown} card @returns {card is Card} */
  function validate(card) {
    if (!completePair(card)) return false;
    if ('explanation' in card && !populated(card.explanation)) return false;
    if (!('options' in card) && !('correctIndex' in card)) return true;
    return 'options' in card && 'correctIndex' in card && validChoices(card.options, card.correctIndex);
  }

  // A fixed format prefix also prevents options starting with %...% from changing scores.
  /** @param {string} value */
  function field(value) {
    return '[html]' + value.trim()
      .replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
      .replace(/[\\{}#=:~]/g, '\\$&')
      .replace(/\r\n?|\n/g, '<br>');
  }

  /** @param {Card} card @param {number} index */
  function question(card, index) {
    const title = '::PodMemory ' + (index + 1) + '::' + field(card.q);
    if (!card.options) return title + ' {####' + field(card.a) + '}';
    const answers = card.options.map((text, i) => (i === card.correctIndex ? '=' : '~') + field(text));
    return [title + ' {', ...answers, '####' + field(card.explanation ?? card.a), '}'].join('\n');
  }

  /** @param {unknown} cards */
  function serialize(cards) {
    if (!Array.isArray(cards) || !cards.length) throw new TypeError('No cards selected');
    const questions = [];
    for (const card of cards) {
      if (!validate(card)) throw new TypeError('Invalid card');
      questions.push(question(card, questions.length));
    }
    return questions.join('\n\n') + '\n';
  }

  const api = Object.freeze({validate, serialize});
  if (typeof window !== 'undefined') Object.assign(window, {PodGift: api});
  if (typeof module !== 'undefined') module.exports = api;
})();
