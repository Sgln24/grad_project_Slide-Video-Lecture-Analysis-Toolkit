export async function lmsApi(path, options = {}) {
    const response = await fetch(`/api/lms${path}`, {
        credentials: 'same-origin',
        ...options,
        headers: {
            ...(options.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
            ...options.headers,
        },
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
        throw new Error(data.detail || data.error || `Request failed (${response.status})`);
    }
    return data;
}
