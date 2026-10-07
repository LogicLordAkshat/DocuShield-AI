/**
 * DocuShield AI — API Client
 * Enterprise-grade multi-layer document forensics client.
 */

const API_CONFIG = {
    // Defaults — user can override via Settings modal
    baseUrl: 'http://localhost:9100',
    endpoints: {
        analyze:       '/api/v1/analyze',
        analyzeUpload: '/api/v1/analyze/upload',
        analyzeAiId:   '/api/v1/analyze-ai-id',
        analyzeGemini: '/api/v1/analyze/gemini',
        health:        '/health',
    },
};

class DocuShieldAPI {
    constructor(baseUrl = API_CONFIG.baseUrl) {
        this.baseUrl = localStorage.getItem('docushield_api_url') || baseUrl;
        this.apiKey  = localStorage.getItem('docushield_api_key') || '';
    }

    /** Persist API URL and key to localStorage */
    setConfig(baseUrl, apiKey) {
        this.baseUrl = baseUrl;
        this.apiKey  = apiKey;
        localStorage.setItem('docushield_api_url', baseUrl);
        localStorage.setItem('docushield_api_key', apiKey);
    }

    /** Build request headers */
    getHeaders(contentType = 'application/json') {
        const headers = {};
        if (contentType) headers['Content-Type'] = contentType;
        if (this.apiKey) headers['x-api-key'] = this.apiKey;
        return headers;
    }

    /**
     * Classic forgery detection — base64 JSON payload
     */
    async analyzeDocument(documentBase64, options = {}) {
        const payload = {
            document:               documentBase64,
            document_type:          options.document_type || 'auto',
            include_heatmap:        options.include_heatmap !== false,
            include_bounding_boxes: options.include_bounding_boxes !== false,
        };

        const response = await fetch(`${this.baseUrl}${API_CONFIG.endpoints.analyze}`, {
            method:  'POST',
            headers: this.getHeaders(),
            body:    JSON.stringify(payload),
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({ message: `HTTP ${response.status}` }));
            throw new Error(err.message || err.detail || 'Analysis failed');
        }

        return response.json();
    }

    /**
     * AI-Generated ID detection — multipart/form-data (file upload)
     */
    async analyzeAiId(file) {
        const form = new FormData();
        form.append('file', file);

        const headers = {};
        if (this.apiKey) headers['x-api-key'] = this.apiKey;

        const response = await fetch(`${this.baseUrl}${API_CONFIG.endpoints.analyzeAiId}`, {
            method:  'POST',
            headers: headers,
            body:    form,
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({ message: `HTTP ${response.status}` }));
            throw new Error(err.message || err.detail || 'AI-ID analysis failed');
        }

        return response.json();
    }

    /** Health check */
    async checkHealth() {
        const response = await fetch(`${this.baseUrl}${API_CONFIG.endpoints.health}`);
        if (!response.ok) throw new Error(`Health check failed: HTTP ${response.status}`);
        return response.json();
    }
}

// Singleton instance
const api = new DocuShieldAPI();
