import { useCallback, useState } from 'react';
import Dashboard from './Dashboard.jsx';
import Login from './Login.jsx';
import './styles.css';

const SOURCE_URL = 'https://github.com/SE-4910-Project-ATLAS/atlas';
const SESSION_ENDED = 'Your session has ended. Please log in again.';

// Implements: FR-34 rev 1
// Nothing but the login is shown until the operator has logged in. The session (token,
// expiry, username) lives only in memory: reloading the page asks for the login again, and
// the token never reaches localStorage or a URL.
export default function App() {
  const [session, setSession] = useState(null);
  const [notice, setNotice] = useState('');

  const logOut = useCallback((expired) => {
    setSession(null);
    setNotice(expired ? SESSION_ENDED : '');
  }, []);

  const logIn = useCallback((newSession) => {
    setNotice('');
    setSession(newSession);
  }, []);

  return (
    <>
      {session ? (
        <Dashboard session={session} onLogout={logOut} />
      ) : (
        <Login onLoggedIn={logIn} notice={notice} />
      )}
      <footer className="footer">
        ATLAS is free software under the GNU AGPL-3.0-or-later.{' '}
        <a href={SOURCE_URL} target="_blank" rel="noreferrer">
          Source code
        </a>
      </footer>
    </>
  );
}
