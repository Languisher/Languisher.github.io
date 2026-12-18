(() => {
  const pageMetadata = new Map();

  function webURL(value, base) {
    try {
      const url = new URL(value, base);
      if (['https:', 'http:'].includes(url.protocol) && !url.username && !url.password) return url;
    } catch { /* Leave other URLs as ordinary Markdown links. */ }
  }

  function addCard(link, url, mode, options) {
    const label = link.textContent.trim();
    const href = link.getAttribute('href');
    const remote = pageMetadata.get(href);
    const metadata = options.metadata?.find?.(entry => entry?.url === href);
    const title = remote?.title || (webURL(label)?.href === url.href ? url.hostname : label || url.hostname);
    const description = link.dataset.glanceDescription || metadata?.description || remote?.description;
    const customImage = link.dataset.glanceImage || metadata?.image;
    const imageURL = customImage ? webURL(customImage, document.baseURI) : remote?.image && webURL(remote.image, url.href);
    const card = document.createElement('span');
    card.className = 'glance-card';
    card.dataset.layout = mode === 'compact' ? 'compact' : 'expanded';

    const text = document.createElement('span');
    text.className = 'glance-card__text';
    const heading = document.createElement('span');
    heading.className = 'glance-card__title';
    heading.textContent = title;
    text.append(heading);
    if (description) {
      const summary = document.createElement('span');
      summary.className = 'glance-card__description';
      summary.textContent = description;
      text.append(summary);
    }
    const domain = document.createElement('small');
    domain.textContent = remote?.siteName || url.host;
    text.append(domain);

    link.replaceWith(card);
    link.classList.add('glance-card__link');
    link.target = '_blank';
    link.relList.add('noopener', 'noreferrer');
    link.replaceChildren(text);
    if (imageURL) {
      const thumbnail = document.createElement('img');
      thumbnail.className = 'glance-card__image';
      thumbnail.alt = '';
      thumbnail.loading = 'lazy';
      thumbnail.referrerPolicy = 'no-referrer';
      thumbnail.src = imageURL.href;
      link.prepend(thumbnail);
    }

    card.append(link);
  }

  function renderGlanceCards(root, options = {}) {
    for (const link of root.querySelectorAll('p > a[href]')) {
      if (link.closest('li, ul, ol') || link.querySelector('img, svg')) continue;
      const url = webURL(link.getAttribute('href'));
      if (!url) continue;
      const nodes = [...link.parentElement.childNodes];
      const index = nodes.indexOf(link);
      const before = nodes.slice(0, index);
      const after = nodes.slice(index + 1);
      if (before.some(node => node.nodeType !== Node.TEXT_NODE || node.textContent.trim())) continue;
      if (after.some(node => node.nodeType !== Node.TEXT_NODE)) continue;
      const suffix = after.map(node => node.textContent).join('').trim();
      const marker = /^%%glance:(compact|expand|embed)%%$/.exec(suffix);
      if (suffix && !marker) continue;
      if (marker) after.forEach(node => node.remove());
      addCard(link, url, marker?.[1], options);
    }
  }

  window.renderGlanceCards = renderGlanceCards;
  for (const data of document.querySelectorAll('script[data-glance-metadata]')) {
    for (const [url, metadata] of Object.entries(JSON.parse(data.textContent))) pageMetadata.set(url, metadata);
  }
  for (const root of document.querySelectorAll('[data-glance-content]')) renderGlanceCards(root);
})();
