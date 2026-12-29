/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        cream: {
          50: '#FFFDF9',
          100: '#FDF8F0',
          200: '#F7EDE0',
          300: '#EEDBC3',
        },
        teal: {
          950: '#042F2E',
          900: '#0B3D3B',
          800: '#0F524E',
          700: '#136A63',
          600: '#0D8A7E',
        },
        amber: {
          400: '#FBBF24',
          500: '#E89B22',
          600: '#C97B12',
        },
        coral: {
          500: '#E0604A',
          600: '#C84733',
        },
        ink: {
          900: '#1A2421',
          700: '#374842',
          500: '#5C6F68',
        },
      },
      fontFamily: {
        display: ['"Fraunces"', 'Georgia', 'serif'],
        sans: ['"Plus Jakarta Sans"', 'Inter', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
      boxShadow: {
        soft: '0 8px 30px -12px rgba(11, 61, 59, 0.12)',
        card: '0 14px 40px -18px rgba(11, 61, 59, 0.18)',
      },
    },
  },
  plugins: [],
};
