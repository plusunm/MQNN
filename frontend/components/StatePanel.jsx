export function StatePanel({ data }) {
  return (
    <div>
      <div>步数：{data.step}</div>
      <div>即时奖励：{(data.reward || 0).toFixed(3)}</div>
      <div>不确定性：{(data.uncertainty || 0).toFixed(3)}</div>
      <div>漂移度：{(data.drift || 0).toFixed(3)}</div>
    </div>
  );
}
