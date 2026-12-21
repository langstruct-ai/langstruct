// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import catppuccin from '@catppuccin/starlight';

// https://astro.build/config
export default defineConfig({
  site: 'https://langstruct.dev',
  integrations: [
    starlight({
      title: 'LangStruct',
      description: 'Python library for LLM-powered structured data extraction with Pydantic schemas, DSPy optimization, and source grounding.',
      logo: {
        src: './src/assets/logo.svg',
        replacesTitle: true,
      },
      head: [
        { tag: 'link', attrs: { rel: 'canonical', href: 'https://langstruct.dev/' } },
        { tag: 'meta', attrs: { property: 'og:site_name', content: 'LangStruct' } },
        { tag: 'meta', attrs: { property: 'og:type', content: 'website' } },
        { tag: 'meta', attrs: { property: 'og:title', content: 'LangStruct — Python Structured Data Extraction' } },
        { tag: 'meta', attrs: { property: 'og:description', content: 'Extract typed, source-grounded data from unstructured text with Python, Pydantic, and DSPy.' } },
        { tag: 'meta', attrs: { property: 'og:url', content: 'https://langstruct.dev/' } },
        { tag: 'meta', attrs: { name: 'twitter:card', content: 'summary' } },
        { tag: 'script', attrs: { type: 'application/ld+json' }, content: JSON.stringify({
          '@context': 'https://schema.org',
          '@graph': [
            { '@type': 'Organization', '@id': 'https://langstruct.dev/#organization', name: 'LangStruct', url: 'https://langstruct.dev/', sameAs: ['https://github.com/langstruct-ai/langstruct', 'https://www.fixture.ai/'] },
            { '@type': 'SoftwareApplication', '@id': 'https://langstruct.dev/#software', name: 'LangStruct', applicationCategory: 'DeveloperApplication', operatingSystem: 'Cross-platform', programmingLanguage: 'Python', description: 'Python library for structured, source-grounded extraction from unstructured text using Pydantic and DSPy.', url: 'https://langstruct.dev/', codeRepository: 'https://github.com/langstruct-ai/langstruct', publisher: { '@id': 'https://langstruct.dev/#organization' } },
          ],
        }) },
        {
          tag: 'script',
          attrs: {
            src: 'https://www.googletagmanager.com/gtag/js?id=G-T356R5ZM51',
            async: true,
          },
        },
        {
          tag: 'script',
          content: `
            window.dataLayer = window.dataLayer || [];
            function gtag(){dataLayer.push(arguments);}
            gtag('js', new Date());
            gtag('config', 'G-T356R5ZM51');
          `,
        },
      ],
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: 'https://github.com/langstruct-ai/langstruct',
        },
      ],
      sidebar: [
        {
          label: 'Getting Started',
          items: [
            { label: 'Overview', link: '/' },
            { label: 'Quick Start', link: '/quickstart/' },
            { label: 'Installation', link: '/installation/' },
            { label: 'Introduction', link: '/getting-started/' },
            { label: 'Why LangStruct?', link: '/why-langstruct/' },
            { label: 'Why We Chose DSPy', link: '/why-dspy/' },
          ],
        },
        {
          label: 'Key Features',
          items: [
            { label: 'Query Parsing', link: '/query-parsing/' },
            { label: 'Source Grounding', link: '/source-grounding/' },
            { label: 'Auto-Optimization', link: '/optimization/' },
            { label: 'RAG Integration', link: '/rag-integration/' },
            { label: 'Agentic GTM Data', link: '/agentic-gtm-data/' },
            { label: 'Refinement', link: '/refinement/' },
            { label: 'Save & Load Extractors', link: '/persistence/' },
          ],
        },
        {
          label: 'Examples',
          items: [
            { label: 'Progressive Examples', link: '/examples/' },
            { label: 'Support Ticket Triage', link: '/examples/support-ticket-triage/' },
            { label: 'Meeting Action Items', link: '/examples/meeting-action-items/' },
            { label: 'Invoice Reconciliation', link: '/examples/invoice-reconciliation/' },
            { label: 'Financial Documents', link: '/examples/financial-documents/' },
            { label: 'Medical Records', link: '/examples/medical-records/' },
            { label: 'Legal Contracts', link: '/examples/legal-contracts/' },
            { label: 'Scientific Papers', link: '/examples/scientific-papers/' },
            { label: 'GEPA Optimization', link: '/examples/gepa/' },
          ],
        },
        {
          label: 'Reference',
          items: [
            { label: 'API Reference', link: '/api/' },
          ],
        },
      ],
      customCss: [
        './src/styles/custom.css',
      ],
      components: {
        ThemeProvider: './src/components/ThemeToggle.astro',
        Hero: './src/components/Hero.astro',
        Footer: './src/components/Footer.astro',
      },
      plugins: [
        catppuccin({
          // Use Latte for light mode, Mocha for dark mode
        }),
      ],
    }),
  ],
});
