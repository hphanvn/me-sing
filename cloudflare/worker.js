import { DurableObject } from "cloudflare:workers";

const CONTAINER_PORT = 8000;
const INACTIVITY_TIMEOUT_MS = 10 * 60 * 1000;
const HEALTH_MAX_ATTEMPTS = 120;
const HEALTH_POLL_DELAY_MS = 250;

export class VocalStudioContainer extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.starting = undefined;
    this.monitored = false;

    const container = ctx.container;
    if (container?.running) {
      void ctx.blockConcurrencyWhile(() =>
        container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS),
      );
      this.observeExit();
    }
  }

  observeExit() {
    const container = this.ctx.container;
    if (!container || this.monitored) return;
    this.monitored = true;
    container
      .monitor()
      .then(() => {
        this.monitored = false;
        console.log(JSON.stringify({ level: "info", event: "container_exit", status: "stopped" }));
      })
      .catch((err) => {
        this.monitored = false;
        console.error(
          JSON.stringify({
            level: "error",
            event: "container_exit",
            status: "error",
            message: err instanceof Error ? err.message : String(err),
          }),
        );
      });
  }

  async startAndWaitForPort() {
    const container = this.ctx.container;
    if (!container) {
      throw new Error("Container binding is not configured on VocalStudioContainer.");
    }

    if (!container.running) {
      // Enable outbound internet so yt-dlp can fetch YouTube karaoke tracks.
      container.start({ enableInternet: true });
      console.log(JSON.stringify({ level: "info", event: "container_start" }));
    }

    this.observeExit();
    await container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS);

    const port = container.getTcpPort(CONTAINER_PORT);
    let lastError;
    for (let attempt = 0; attempt < HEALTH_MAX_ATTEMPTS; attempt++) {
      try {
        const probe = await port.fetch("http://container/api/health", {
          signal: AbortSignal.timeout(1500),
        });
        await probe.body?.cancel();
        if (probe.ok) {
          return;
        }
        lastError = new Error(`Health check returned HTTP ${probe.status}`);
      } catch (err) {
        lastError = err;
      }
      await scheduler.wait(HEALTH_POLL_DELAY_MS);
    }

    throw new Error(`Container did not become ready on port ${CONTAINER_PORT}`, {
      cause: lastError,
    });
  }

  async fetch(request) {
    this.starting ??= this.startAndWaitForPort().finally(() => {
      this.starting = undefined;
    });
    await this.starting;

    const url = new URL(request.url);
    url.protocol = "http:";
    url.host = "container";
    const forwarded = new Request(url, request);
    forwarded.headers.delete("host");
    return this.ctx.container.getTcpPort(CONTAINER_PORT).fetch(forwarded);
  }
}

export default {
  async fetch(request, env) {
    try {
      // Route all requests through one deterministic DO instance so SQLite state,
      // prepared tracks, polling, and A/B audio streams share the same container disk.
      return await env.VOCALSTUDIO_CONTAINER.getByName("primary").fetch(request);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(JSON.stringify({ level: "error", event: "proxy_error", message }));
      return new Response(
        JSON.stringify({ error: "VocalStudio container is starting or unavailable. Please retry." }),
        {
          status: 503,
          headers: {
            "content-type": "application/json",
            "retry-after": "5",
          },
        },
      );
    }
  },
};
