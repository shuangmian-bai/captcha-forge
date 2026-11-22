import { useCallback, useEffect, useState } from "react";
import { api, getToken, setToken } from "./api/client";
import type { CaptchaType, DatasetInfo } from "./api/types";
import { CatalogPanel } from "./features/catalog-panel";
import { SolverConsole } from "./features/solver-console";

export default function App() {
  const [types, setTypes] = useState<CaptchaType[]>([]);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [sources, setSources] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [token, setTokenState] = useState(getToken());
  const [loaded, setLoaded] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const [catalog, sets] = await Promise.all([api.catalog(), api.datasets()]);
      setTypes(catalog.types);
      setSources(catalog.sources);
      setDatasets(sets.datasets);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoaded(true);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  function saveToken(value: string) {
    setTokenState(value);
    setToken(value.trim());
    void refresh();
  }

  return (
    <div className="app">
      <header className="app__head">
        <div>
          <h1>CaptchaForge</h1>
          <p className="hint">
            可扩展验证码识别平台：类型可扩、处理方式可扩、每个预处理变体独立子模，结果按可信度排序返回。
          </p>
        </div>
        <label className="token">
          API Token
          <input
            type="password"
            placeholder="未配置鉴权时留空"
            value={token}
            onChange={(event) => saveToken(event.target.value)}
          />
        </label>
      </header>

      {error ? <p className="error">错误：{error}</p> : null}
      {!loaded ? <p className="hint">加载目录...</p> : null}

      <main className="app__body">
        <SolverConsole types={types} onError={setError} />
        <CatalogPanel
          types={types}
          datasets={datasets}
          sources={sources}
          onReload={() => void refresh()}
          onError={setError}
        />
      </main>
    </div>
  );
}
