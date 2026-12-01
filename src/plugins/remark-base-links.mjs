/**
 * Prefixes root-relative Markdown links ("/deep-learning/softmax/") with the
 * configured Astro `base`, so notes can link to each other with clean paths
 * and still work when deployed to a GitHub Pages sub-path.
 * @param {{ base?: string }} options
 */
export default function remarkBaseLinks(options = {}) {
	const base = (options.base ?? '/').replace(/\/$/, '');
	/** @param {any} node */
	const visit = (node) => {
		if (node.type === 'link' && typeof node.url === 'string' && /^\/(?!\/)/.test(node.url)) {
			if (base && !node.url.startsWith(base + '/')) node.url = base + node.url;
		}
		if (Array.isArray(node.children)) node.children.forEach(visit);
	};
	return (/** @type {any} */ tree) => visit(tree);
}
