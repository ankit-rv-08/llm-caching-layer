import { Redis } from "@upstash/redis";
import { KeyValueStore } from "../types";

export interface UpstashRedisStoreOptions {
  client?: Redis;
  url?: string;
  token?: string;
  prefix?: string;
}

export class UpstashRedisStore implements KeyValueStore {
  private client: Redis;
  private prefix: string;

  constructor(options: UpstashRedisStoreOptions = {}) {
    if (options.client) {
      this.client = options.client;
    } else if (options.url && options.token) {
      this.client = new Redis({ url: options.url, token: options.token });
    } else {
      this.client = Redis.fromEnv();
    }
    this.prefix = options.prefix || "llm_cache:";
  }

  private formatKey(key: string): string {
    return `${this.prefix}${key}`;
  }

  async get(key: string): Promise<string | null> {
    try {
      const res = await this.client.get<string>(this.formatKey(key));
      return res ?? null;
    } catch (err) {
      console.error("[UpstashRedisStore] GET error:", err);
      return null;
    }
  }

  async set(key: string, value: string, ttlSeconds?: number): Promise<void> {
    try {
      const formatted = this.formatKey(key);
      if (ttlSeconds && ttlSeconds > 0) {
        await this.client.set(formatted, value, { ex: ttlSeconds });
      } else {
        await this.client.set(formatted, value);
      }
    } catch (err) {
      console.error("[UpstashRedisStore] SET error:", err);
    }
  }

  async delete(key: string): Promise<void> {
    try {
      await this.client.del(this.formatKey(key));
    } catch (err) {
      console.error("[UpstashRedisStore] DEL error:", err);
    }
  }
}
