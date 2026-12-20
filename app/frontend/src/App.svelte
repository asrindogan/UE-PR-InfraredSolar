<script>
  import { onMount } from 'svelte';
  let models = null;
  let error = '';
  onMount(async () => {
    try {
      const r = await fetch('/api/models');
      models = await r.json();
    } catch (e) {
      error = String(e);
    }
  });
</script>
<h1>Solar Defects MVP</h1>
{#if error}
  <p style='color:red'>Error: {error}</p>
{:else if models}
  <pre>{JSON.stringify(models, null, 2)}</pre>
{:else}
  <p>Loading...</p>
{/if}
