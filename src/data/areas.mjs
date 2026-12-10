// @ts-check
/**
 * Site hierarchy: area → topic. Folder names under src/content/docs must match.
 * The order here is the learning order (sidebar, topic map, home page).
 * Used by astro.config.mjs (sidebar), src/data/notes.ts and the build checks.
 */
export const AREAS = [
	{
		id: 'foundations',
		label: 'Foundations',
		blurb: 'Maths, losses, optimizers, normalization and the numerics every later page relies on.',
		topics: [
			{ id: 'math', label: 'Maths' },
			{ id: 'numerics', label: 'Number formats & precision' },
			{ id: 'building-blocks', label: 'Building blocks' },
			{ id: 'losses', label: 'Loss functions' },
			{ id: 'optimization', label: 'Optimization' },
			{ id: 'normalization', label: 'Normalization' },
			{ id: 'regularization', label: 'Regularization' },
		],
	},
	{
		id: 'nlp',
		label: 'NLP foundations',
		blurb: 'How text becomes numbers: classic representations, embeddings, tokenizers and encoder models.',
		topics: [
			{ id: 'text-representation', label: 'Text representation' },
			{ id: 'tokenization', label: 'Tokenization' },
			{ id: 'encoder-models', label: 'Encoder models' },
		],
	},
	{
		id: 'transformers',
		label: 'Transformers',
		blurb: 'Attention, position, the KV cache and the tricks that make long context affordable.',
		topics: [
			{ id: 'attention', label: 'Attention' },
			{ id: 'position', label: 'Positional encoding' },
			{ id: 'efficient-attention', label: 'Efficient attention' },
			{ id: 'long-context-attention', label: 'Long-context attention' },
			{ id: 'architecture', label: 'Architectures' },
		],
	},
	{
		id: 'pretraining',
		label: 'Pretraining',
		blurb: 'Objectives, training systems, scaling laws, hyperparameters and reading the loss curve.',
		topics: [
			{ id: 'objectives', label: 'Objectives & data' },
			{ id: 'systems', label: 'Training systems' },
			{ id: 'scaling', label: 'Scaling' },
			{ id: 'hyperparameters', label: 'Hyperparameters' },
			{ id: 'diagnostics', label: 'Diagnostics' },
		],
	},
	{
		id: 'fine-tuning',
		label: 'Fine-tuning',
		blurb: 'When to fine-tune, how SFT works, SFT data and parameter-efficient methods.',
		topics: [
			{ id: 'foundations', label: 'Foundations' },
			{ id: 'sft', label: 'Training methods' },
			{ id: 'data', label: 'SFT data' },
			{ id: 'peft', label: 'Parameter-efficient (PEFT)' },
			{ id: 'training', label: 'Running a fine-tune' },
		],
	},
	{
		id: 'alignment',
		label: 'Alignment',
		blurb: 'Reward models, RLHF, DPO, GRPO and the family of preference methods.',
		topics: [
			{ id: 'foundations', label: 'Foundations' },
			{ id: 'rewards', label: 'Rewards' },
			{ id: 'methods', label: 'Methods' },
			{ id: 'practice', label: 'In practice' },
		],
	},
	{
		id: 'post-training',
		label: 'Post-training: problems & skills',
		blurb: 'What goes wrong after training and how to teach a skill, across SFT, preference tuning and RL.',
		topics: [
			{ id: 'failure-modes', label: 'What goes wrong' },
			{ id: 'capabilities', label: 'Teaching a skill' },
		],
	},
	{
		id: 'evaluation',
		label: 'Evaluation',
		blurb: 'Perplexity, benchmarks, LLM-as-judge and designing evals you can trust.',
		topics: [
			{ id: 'training-metrics', label: 'Metrics' },
			{ id: 'benchmarks', label: 'Benchmarks' },
			{ id: 'judging', label: 'Judging' },
			{ id: 'design', label: 'Eval design' },
		],
	},
	{
		id: 'inference',
		label: 'Inference',
		blurb: 'Why decoding is memory-bound, serving systems, quantization and decoding strategies.',
		topics: [
			{ id: 'bottlenecks', label: 'Bottlenecks' },
			{ id: 'serving', label: 'Serving' },
			{ id: 'quantization', label: 'Quantization' },
			{ id: 'decoding', label: 'Decoding' },
		],
	},
	{
		id: 'multimodal',
		label: 'Multimodal',
		blurb: 'How images, audio and video enter a language model and how the model is trained.',
		topics: [
			{ id: 'vision', label: 'Vision' },
			{ id: 'training', label: 'Training' },
			{ id: 'audio-video', label: 'Audio & video' },
		],
	},
	{
		id: 'mlops',
		label: 'MLOps',
		blurb: 'Deploying, scaling and monitoring models on AWS.',
		topics: [{ id: 'aws', label: 'AWS' }],
	},
	{
		id: 'debugging',
		label: 'Debugging',
		blurb: 'Symptom → root cause → fix for training failures that are concepts of their own.',
		topics: [
			{ id: 'methodology', label: 'Methodology' },
			{ id: 'data', label: 'Data problems' },
			{ id: 'infra', label: 'Infra problems' },
		],
	},
	{
		id: 'playbooks',
		label: 'Playbooks',
		blurb: 'End-to-end case studies that tie the concepts together.',
		topics: [{ id: 'case-studies', label: 'Case studies' }],
	},
];

/** @param {string} slug e.g. "fine-tuning/peft/lora" */
export function locate(slug) {
	const [areaId, topicId] = slug.split('/');
	const area = AREAS.find((a) => a.id === areaId);
	const topic = area?.topics.find((t) => t.id === topicId);
	return { area, topic };
}
