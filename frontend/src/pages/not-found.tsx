import { Link } from "react-router";

import { PageHeader } from "../components/ui";

export function NotFoundPage() {
  return (
    <>
      <PageHeader title="Page not found">Nothing lives at this address.</PageHeader>
      <Link to="/" className="underline">
        Go to the dashboard
      </Link>
    </>
  );
}
