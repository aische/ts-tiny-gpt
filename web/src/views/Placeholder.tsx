export function Placeholder({ title, issue }: { title: string; issue: number | null }) {
  return (
    <section>
      <h1>{title}</h1>
      <p className="muted">Not built yet{issue ? ` (issue ${issue})` : ''}.</p>
    </section>
  );
}
